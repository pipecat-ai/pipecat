#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import locale
import unittest

from pipecat.utils.text.alnum_utils import alnum_only
from pipecat.utils.text.transforms.acronyms import normalize_acronyms
from pipecat.utils.text.transforms.currency import expand_currency
from pipecat.utils.text.transforms.dates import normalize_dates
from pipecat.utils.text.transforms.email import email_to_speech
from pipecat.utils.text.transforms.numbers import expand_numbers
from pipecat.utils.text.transforms.percentages import expand_percentages
from pipecat.utils.text.transforms.phone import expand_phone_numbers
from pipecat.utils.text.transforms.replacements import replace_text
from pipecat.utils.text.transforms.strip_markdown import StripMarkdown, strip_markdown
from pipecat.utils.text.transforms.units import expand_units
from pipecat.utils.text.transforms.voice_formatter import VoiceFormatter


class TestStripMarkdown(unittest.IsolatedAsyncioTestCase):
    async def test_bold(self):
        result = await strip_markdown("**Hello** world", "*")
        self.assertEqual(result, "Hello world")

    async def test_italic_asterisk(self):
        result = await strip_markdown("*italic*", "*")
        self.assertEqual(result, "italic")

    async def test_italic_underscore(self):
        result = await strip_markdown("_italic_", "*")
        self.assertEqual(result, "italic")

    async def test_headers(self):
        result = await strip_markdown("# Title\n\nBody", "*")
        self.assertNotIn("#", result)
        self.assertIn("Title", result)

    async def test_atx_headers(self):
        for level in range(1, 7):
            marker = "#" * level
            with self.subTest(level=level):
                self.assertEqual(await strip_markdown(f"{marker} Title {marker}", "*"), "Title")

        cases = {
            "## Subtitle ###": "Subtitle",
            "## Title ##\n\nBody": "Title\n\nBody",
            "## Title ##  \r\nBody": "Title\r\nBody",
            "## ##": "",
            "#\nBody": "\nBody",
            "#\r\nBody": "\r\nBody",
            "## Title   ": "Title",
            "# Press `#`": "Press #",
            "# **Title ##**": "Title ##",
            "# [Press #](https://example.com)": "Press #",
            "# Press #```removed```": "Press",
            "# - item ##": "item",
            "## C#": "C#",
            "## Title#": "Title#",
            r"## Literal \#": "Literal #",
            "#hashtag": "#hashtag",
            "####### Literal ##": "####### Literal ##",
            "Text # Title ##": "Text # Title ##",
            "> ## Quoted ##": "Quoted",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await strip_markdown(text, "*"), expected)

    async def test_inline_code(self):
        result = await strip_markdown("`code`", "*")
        self.assertEqual(result, "code")

    async def test_inline_code_delimiter_lengths(self):
        cases = {
            "Use ``__init__`` here.": "Use __init__ here.",
            "Use ``a ` b`` here.": "Use a ` b here.",
            "Use `a `` b` here.": "Use a `` b here.",
            "``one ` two`` and `three`": "one ` two and three",
            "**bold ``a ` b``** end": "bold a ` b end",
            "``first\nsecond``": "first\nsecond",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await strip_markdown(text, "*"), expected)

    async def test_double_backtick_code_keeps_link_markup(self):
        for strip_urls in (True, False):
            transform = StripMarkdown(strip_urls=strip_urls)
            for text, expected in (
                ("``[label](url)``", "[label](url)"),
                ("``![alt](image.png)``", "![alt](image.png)"),
            ):
                with self.subTest(strip_urls=strip_urls, text=text):
                    self.assertEqual(await transform(text, "*"), expected)

    async def test_unmatched_code_delimiters(self):
        for text in ("Use ``unclosed` here.", "Use `unclosed`` here.", "Use ``unclosed here."):
            with self.subTest(text=text):
                self.assertEqual(await strip_markdown(text, "*"), text)

    async def test_fenced_code_with_backticks_removed(self):
        for fence in ("```", "~~~"):
            with self.subTest(fence=fence):
                text = f"Before {fence}python\nvalue = `code`\n{fence} after ``shown``."
                self.assertEqual(await strip_markdown(text, "*"), "Before  after shown.")

    async def test_inline_code_content_kept(self):
        cases = {
            "call `__init__` please": "call __init__ please",
            "`*args`": "*args",
            "`# comment`": "# comment",
            "`> quoted`": "> quoted",
            "`- item`": "- item",
            "**bold `__x__`** end": "bold __x__ end",
            "- `*x*` item": "*x* item",
            "`a_b` and `c*d`": "a_b and c*d",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await strip_markdown(text, "*"), expected)

    async def test_alnum_preserving(self):
        text = "**Hello** and _world_"
        result = await strip_markdown(text, "*")
        self.assertEqual(alnum_only(result), alnum_only(text))

    async def test_link_markup_in_inline_code_kept(self):
        cases = {
            "Use `[label](https://example.com)` here.": ("Use [label](https://example.com) here."),
            "Use `![alt](image.png)` here.": "Use ![alt](image.png) here.",
            "`[Python](https://example.com/Python_(language))`": (
                "[Python](https://example.com/Python_(language))"
            ),
        }
        for strip_urls in (True, False):
            transform = StripMarkdown(strip_urls=strip_urls)
            for text, expected in cases.items():
                with self.subTest(strip_urls=strip_urls, text=text):
                    self.assertEqual(await transform(text, "*"), expected)

    async def test_inline_code_and_normal_links(self):
        cases = {
            "[Guide](https://example.com) shows `[label](url)` and `![alt](image.png)`.": (
                "Guide shows [label](url) and ![alt](image.png)."
            ),
            "Read [`__init__`](https://example.com).": "Read __init__.",
            "[Link](`url`) followed by `[label](target)`.": ("Link followed by [label](target)."),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await strip_markdown(text, "*"), expected)

    async def test_no_change_to_plain_text(self):
        text = "Hello world"
        result = await strip_markdown(text, "*")
        self.assertEqual(result, text)

    async def test_content_asterisks_kept(self):
        cases = {
            "Press * then #": "Press * then #",
            "5 * 3 = 15": "5 * 3 = 15",
            "2 * 3 * 4 = 24": "2 * 3 * 4 = 24",
            "Use the * key, then * again": "Use the * key, then * again",
            "2*3*4 is 24": "2*3*4 is 24",
            "2**3 is 8": "2**3 is 8",
            "Type \\*literal\\* asterisks": "Type *literal* asterisks",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_escaped_characters_kept_as_text(self):
        cases = {
            "Set my\\_var\\_name first": "Set my_var_name first",
            "Use \\_init\\_ here": "Use _init_ here",
            "\\# Not a heading": "# Not a heading",
            "\\- Not a bullet": "- Not a bullet",
            "\\[Not a link\\](x)": "[Not a link](x)",
            "Keep \\~\\~this\\~\\~": "Keep ~~this~~",
            "A \\\\ backslash": "A \\ backslash",
            "Code `a\\_b` stays": "Code a\\_b stays",
            "C:\\Users\\me": "C:\\Users\\me",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_list_bullets(self):
        cases = {
            "\n- Coffee for three dollars.": "\nCoffee for three dollars.",
            "- Step one.\n    - Sub step.": "Step one.\n    Sub step.",
            "* item one\n* item two": "item one\nitem two",
            "+ plus item": "plus item",
            "1. First\n2. Second": "1. First\n2. Second",
            "a - b": "a - b",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_strikethrough_dropped(self):
        cases = {
            "The price was ~~ten~~ eight dollars.": "The price was eight dollars.",
            "It is ~~not ready~~ ready now.": "It is ready now.",
            "~~Old.~~ New.": " New.",
            "About ~~ 5 minutes": "About ~~ 5 minutes",
            "Roughly ~5 minutes": "Roughly ~5 minutes",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_links_reduced_to_label(self):
        cases = {
            "See [the docs](https://example.com/docs) here.": "See the docs here.",
            "See ![a cat](cat.png) here.": "See a cat here.",
            "Go to [example.com](https://example.com).": "Go to example.com.",
            "Visit https://example.com today": "Visit https://example.com today",
            "[**bold** link](x)": "bold link",
            "See [Python (language)](https://en.wikipedia.org/wiki/Python_(language)) now.": (
                "See Python (language) now."
            ),
            '![chart](c.png "Q3 (draft)")': "chart",
            "Read [the [beta] guide](https://example.com/guide).": "Read the [beta] guide.",
            "Open [the page](https://example.com/a_(b) now.": "Open the page now.",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_links_kept(self):
        keep = StripMarkdown(strip_urls=False)
        text = "See [the docs](https://example.com/docs) here."
        self.assertEqual(await keep(text, "*"), text)

    async def test_horizontal_rules(self):
        cases = {
            "First\r\n---\r\nSecond": "First\r\nSecond",
            "* * *\r\nNext": "Next",
            "___\r\n": "",
            "First part.\n\n---\n\nSecond part.": "First part.\n\n\nSecond part.",
            "* * *\ntext": "text",
            "___\ntext": "text",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_blockquote_markers(self):
        cases = {
            "> A quote.": "A quote.",
            "> **Note:** a quote.": "Note: a quote.",
            "> - item one\n> - item two": "item one\nitem two",
            "> # Heading": "Heading",
            "> > Nested quote.": "Nested quote.",
            ">> Nested quote.": "Nested quote.",
            "> 1. First": "1. First",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)

    async def test_blockquote_marker_edge_cases(self):
        cases = {
            "> a\n>\n> b": "a\n\nb",
            "> a\r\n> b": "a\r\nb",
            "a > b": "a > b",
            "5 >= 3": "5 >= 3",
        }
        for text, expected in cases.items():
            self.assertEqual(await strip_markdown(text, "*"), expected, text)


class TestExpandPhoneNumbers(unittest.IsolatedAsyncioTestCase):
    async def test_dashes(self):
        result = await expand_phone_numbers("Call 123-456-7890", "*")
        self.assertIn("1 2 3", result)

    async def test_dots(self):
        result = await expand_phone_numbers("123.456.7890", "*")
        self.assertIn("1 2 3", result)

    async def test_alnum_preserving(self):
        text = "123-456-7890"
        result = await expand_phone_numbers(text, "*")
        self.assertEqual(alnum_only(result), alnum_only(text))

    async def test_international_numbers_by_country_code(self):
        # The longest number for each calling code with its own limit.
        numbers = (
            "+1 201-555-0123",
            "+7 301 123-45-67",
            "+20 10 01234567",
            "+27 10 123 4567",
            "+30 21 2345 6789",
            "+31 10 123 456701",
            "+32 450 00 12 34",
            "+33 1 23 45 67 89",
            "+34 810 12 34 56",
            "+36 20 123 4567",
            "+39 02 1234 567801",
            "+40 21 123 4567",
            "+41 21 234 56 78",
            "+44 121 234 5678",
            "+45 32 12 34 56",
            "+46 70 123 45 67",
            "+47 21 23 45 67",
            "+48 12 345 67 89",
            "+51 912 345 678",
            "+52 200 123 4567",
            "+53 7 123456701",
            "+54 9 11 2345-6789",
            "+55 11 96123-4567",
            "+56 600 123 456",
            "+57 601 2345678",
            "+58 212-1234567",
            "+60 3-2385 67890",
            "+61 2 1234 5678",
            "+62 21 8350123012",
            "+63 905 123 4567",
            "+64 21 123 45670",
            "+65 6123 4567",
            "+66 81 234 5678",
            "+81 90-1234-5678",
            "+82 10-2000-0000",
            "+84 210 1234 567",
            "+86 131 2345 6789",
            "+90 212 345 67 89",
            "+91 74104 10123",
            "+92 21 23456789",
            "+93 23 456 7890",
            "+94 112 345 678",
            "+95 9 212 345601",
            "+98 21 2345 6789",
            "+212 5 20 12 34 56",
            "+213 551 23 45 67",
            "+216 30 010 123",
            "+218 21-2345678",
            "+233 30 234 5678",
            "+234 2033 12 3456",
            "+240 333 091 234",
            "+250 250 123 456",
            "+251 11 111 2345",
            "+252 7 11234560",
            "+254 20 2012345",
            "+255 22 234 5678",
            "+256 31 2345678",
            "+257 22 20 12 34",
            "+261 20 21 234 56",
            "+351 21 234 5678",
            "+352 628 123 45601",
            "+353 85 012 34560",
            "+354 410 123401",
            "+355 67 212 3456",
            "+356 2100 1234",
            "+358 13 12345670",
            "+359 43 012 3450",
            "+370 312 34567",
            "+371 63 123 456",
            "+372 5123 4567",
            "+374 10 123456",
            "+375 152 45-09-11",
            "+380 3112 34567",
            "+385 92 123 4567",
            "+386 1 234 56 78",
            "+387 30 212-3450",
            "+389 2 201 2345",
            "+420 212 345 678",
            "+421 2 212 345 67",
            "+502 2245 6789",
            "+503 2123 4567",
            "+504 2212-3456",
            "+505 2123 4567",
            "+506 2212 3456",
            "+507 6123-4567",
            "+509 22 45 3300",
            "+591 2 2123456",
            "+593 99 123 4567",
            "+595 21 234 5678",
            "+598 2123 1234",
            "+852 2123 4567",
            "+855 23 756 7890",
            "+856 20 23 123 456",
            "+880 1812-345678",
            "+886 2 2123 4567",
            "+961 71 123 456",
            "+962 7 9012 3456",
            "+963 11 234 5678",
            "+964 791 234 5678",
            "+965 2234 5678",
            "+966 11 234 5678",
            "+967 712 345 678",
            "+968 23 123456",
            "+971 50 123 4567",
            "+973 1700 1234",
            "+974 4412 3456",
            "+976 5312 345601",
            "+977 984-1234567",
            "+994 12 312 34 56",
            "+995 32 212 34 56",
            "+996 312 123 456",
            "+998 66 905 01 23",
        )
        for number in numbers:
            with self.subTest(number=number):
                spaced = " ".join(c for c in number if c.isdigit())
                self.assertEqual(
                    await expand_phone_numbers(f"Call {number} now.", "*"),
                    f"Call {spaced} now.",
                )
                # A digit that follows is over the limit, so it stays apart.
                self.assertEqual(
                    await expand_phone_numbers(f"Call {number} 5 times", "*"),
                    f"Call {spaced} 5 times",
                )

    async def test_international_number_groupings(self):
        for number in (
            "+919876543210",
            "+91 98765 43210",
            "+91-98765-43210",
            "+91.987.654.3210",
            "+91 987 654 3210",
        ):
            self.assertEqual(
                await expand_phone_numbers(f"Call {number} 24 hours a day", "*"),
                "Call 9 1 9 8 7 6 5 4 3 2 1 0 24 hours a day",
                number,
            )

    async def test_international_service_number_longer_than_country_limit(self):
        cases = {
            "+61 1300 123 456": "6 1 1 3 0 0 1 2 3 4 5 6",
            "+61 1800 123 456": "6 1 1 8 0 0 1 2 3 4 5 6",
            "+61 1900 123 456": "6 1 1 9 0 0 1 2 3 4 5 6",
            "+65 1800 123 4567": "6 5 1 8 0 0 1 2 3 4 5 6 7",
            "+65 1900 123 4567": "6 5 1 9 0 0 1 2 3 4 5 6 7",
            "+91 1800 123 4567": "9 1 1 8 0 0 1 2 3 4 5 6 7",
            "+91 1860 345 1234": "9 1 1 8 6 0 3 4 5 1 2 3 4",
        }
        for number, expected in cases.items():
            self.assertEqual(await expand_phone_numbers(number, "*"), expected, number)

    async def test_international_number_ends_at_punctuation(self):
        for after in (", 24", ". 24", "  24", " (24"):
            self.assertEqual(
                await expand_phone_numbers(f"+44 7911 1234{after}", "*"),
                f"4 4 7 9 1 1 1 2 3 4{after}",
                after,
            )

    async def test_international_number_with_unlisted_country_code(self):
        cases = {
            "+43 664 123456": "4 3 6 6 4 1 2 3 4 5 6",
            "+49 30 1234567": "4 9 3 0 1 2 3 4 5 6 7",
        }
        for number, expected in cases.items():
            self.assertEqual(await expand_phone_numbers(number, "*"), expected, number)

    async def test_no_match_for_plus_numbers_that_are_not_phone_numbers(self):
        for text in (
            "up +25 points",
            "+3.14159265",
            "+1234567.50",
            "+1234567",
            "+1,500,000 users",
            "+9198765432101",
            "+1234567890123456",
            "2+12345678",
            "98765 43210",
        ):
            self.assertEqual(await expand_phone_numbers(text, "*"), text, text)

    async def test_no_change_to_non_phone(self):
        text = "Hello world"
        result = await expand_phone_numbers(text, "*")
        self.assertEqual(result, text)

    async def test_no_match_inside_longer_digit_sequence(self):
        # A 16-digit credit card number must not be treated as a phone number.
        text = "Card 4111111111111111 is invalid"
        result = await expand_phone_numbers(text, "*")
        self.assertEqual(result, text)

    async def test_no_match_in_decimal_fraction(self):
        # The digits after a decimal point are not a phone number.
        for text in ("Pi is approximately 3.1415926535.", "Latitude 40.7127753000"):
            self.assertEqual(await expand_phone_numbers(text, "*"), text, text)

    async def test_no_match_in_currency_amount(self):
        for text in ("The budget is $2500000000.", "It cost ₹2500000000 to build"):
            self.assertEqual(await expand_phone_numbers(text, "*"), text, text)

    async def test_dotted_number_with_country_code(self):
        result = await expand_phone_numbers("Call 1.800.555.1234 or 800.555.1234", "*")
        self.assertEqual(result, "Call 1 8 0 0 5 5 5 1 2 3 4 or 8 0 0 5 5 5 1 2 3 4")


class TestNormalizeAcronyms(unittest.IsolatedAsyncioTestCase):
    async def test_nasa(self):
        result = await normalize_acronyms("NASA launched", "*")
        self.assertIn("N A S A", result)

    async def test_http(self):
        result = await normalize_acronyms("HTTP request", "*")
        self.assertIn("H T T P", result)

    async def test_alnum_preserving(self):
        text = "NASA and HTTP"
        result = await normalize_acronyms(text, "*")
        self.assertEqual(alnum_only(result), alnum_only(text))

    async def test_does_not_split_camelcase(self):
        text = "iPhone"
        result = await normalize_acronyms(text, "*")
        self.assertEqual(result, text)


class TestReplaceText(unittest.IsolatedAsyncioTestCase):
    async def test_exact_match(self):
        transform = replace_text([(r"\bDr\.", "Doctor")])
        result = await transform("Dr. Smith", "*")
        self.assertIn("Doctor", result)

    async def test_multiple_replacements(self):
        transform = replace_text([(r"\bSt\.", "Street"), (r"\bvs\b", "versus")])
        result = await transform("Main St. vs Oak St.", "*")
        self.assertIn("Street", result)
        self.assertIn("versus", result)

    async def test_no_match_unchanged(self):
        transform = replace_text([("xyz", "abc")])
        result = await transform("Hello world", "*")
        self.assertEqual(result, "Hello world")

    async def test_word_splitting_replacement(self):
        """A replacement is allowed to turn one word into several."""
        transform = replace_text([(r"\bBODYPUMP\b", "body pump")])
        result = await transform("Try BODYPUMP on Monday morning.", "*")
        self.assertEqual(result, "Try body pump on Monday morning.")

    async def test_case_only_replacement(self):
        """A replacement is allowed to change only the case of a word."""
        transform = replace_text([(r"\bSQL\b", "sql")])
        result = await transform("Contact SQL support today.", "*")
        self.assertEqual(result, "Contact sql support today.")

    async def test_inline_ipa_tag_replacement(self):
        transform = replace_text([(r"\bleisure\b", "<<l|ɛ|ʒ|ə|r>>")])
        result = await transform("The leisure centre opens at six.", "*")
        self.assertIn("<<l|ɛ|ʒ|ə|r>>", result)

    async def test_ssml_phoneme_tag_replacement(self):
        """A word can be wrapped in an SSML phoneme tag (e.g. ElevenLabs'
        <phoneme alphabet="ipa" ph="...">word</phoneme>) instead of respelled."""
        transform = replace_text(
            [(r"(?i)\bSiobhan\b", '<phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>')]
        )
        result = await transform("My name is Siobhan.", "*")
        self.assertIn('<phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>', result)


class TestNormalizeCollapsesCaseAndSplitReplacements(unittest.IsolatedAsyncioTestCase):
    """Whether alnum_only() treats a case-only or word-splitting replacement as
    unchanged. alnum_only() lowercases text and drops whitespace/punctuation, so a
    replacement that only changes case, or that splits one word into several,
    normalizes identically on both sides even though the original text cannot be
    recovered by simple proportional advancement.
    """

    async def test_word_split_normalizes_the_same_as_original(self):
        transform = replace_text([(r"\bBODYPUMP\b", "body pump")])
        result = await transform("BODYPUMP", "*")
        self.assertEqual(alnum_only(result), alnum_only("BODYPUMP"))

    async def test_case_change_normalizes_the_same_as_original(self):
        transform = replace_text([(r"\bSQL\b", "sql")])
        result = await transform("SQL", "*")
        self.assertEqual(alnum_only(result), alnum_only("SQL"))

    async def test_pronunciation_respelling_does_not_normalize_the_same(self):
        """Contrast case: a genuine 1-to-1 respelling ("leisure" -> "lezher") does
        change the normalized alnum content, so it is correctly flagged as transformed."""
        transform = replace_text([(r"\bleisure\b", "lezher")])
        result = await transform("leisure", "*")
        self.assertNotEqual(alnum_only(result), alnum_only("leisure"))

    async def test_ssml_phoneme_tag_normalizes_the_same_as_original(self):
        """An SSML phoneme tag wraps the word without altering it, so tag-stripped
        normalization matches the original — unlike a respelling. (The wrapping
        markup itself is still picked up as a transformed segment by
        TextSegmentMap, not by alnum_only() here.)"""
        transform = replace_text(
            [(r"\bSiobhan\b", '<phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>')]
        )
        result = await transform("Siobhan", "*")
        self.assertEqual(alnum_only(result), alnum_only("Siobhan"))


class TestExpandPercentages(unittest.IsolatedAsyncioTestCase):
    async def test_integer_percent(self):
        result = await expand_percentages()("50% off", "*")
        self.assertIn("percent", result)
        self.assertNotIn("%", result)

    async def test_decimal_percent(self):
        result = await expand_percentages()("3.5% rate", "*")
        self.assertIn("percent", result)

    async def test_alnum_changes(self):
        text = "50%"
        result = await expand_percentages()(text, "*")
        self.assertNotEqual(alnum_only(result), alnum_only(text))

    async def test_range(self):
        # The dash of a range is read as "to", not left between a digit and a word.
        self.assertEqual(await expand_percentages()("a 5-10% rise", "*"), "a 5 to ten percent rise")
        self.assertEqual(await expand_percentages()("a 5–10% rise", "*"), "a 5 to ten percent rise")
        self.assertEqual(
            await expand_percentages()("2.5 - 3% fees", "*"), "2.5 to three percent fees"
        )
        self.assertEqual(await expand_percentages()("5%-10%", "*"), "five percent to ten percent")

    async def test_range_lookalikes_unchanged(self):
        # A dash that is not a range between two standalone numbers is left alone.
        self.assertEqual(await expand_percentages()("Q3-5%", "*"), "Q3-five percent")
        self.assertEqual(await expand_percentages()("+/-5%", "*"), "+/-five percent")
        self.assertEqual(await expand_percentages()("1-2-3%", "*"), "1-2-three percent")
        self.assertEqual(await expand_percentages()("2025-2026", "*"), "2025-2026")
        self.assertEqual(await expand_percentages()("5-10 km", "*"), "5-10 km")
        self.assertEqual(
            await expand_percentages()("5% -2%", "*"), "five percent minus two percent"
        )

    async def test_negative(self):
        # A leading minus sign is spoken, not dropped in front of the words.
        self.assertEqual(
            await expand_percentages()("down -5% today", "*"), "down minus five percent today"
        )
        self.assertEqual(
            await expand_percentages()("(−2.5%)", "*"), "(minus two point five percent)"
        )
        self.assertEqual(await expand_percentages()("-5%", "*"), "minus five percent")

    async def test_range_and_negative_with_trailing_zeros(self):
        transform = expand_percentages(read_trailing_zeros=True)
        self.assertEqual(await transform("5.0-10.50%", "*"), "5.0 to ten point five zero percent")
        self.assertEqual(await transform("-1.10%", "*"), "minus one point one zero percent")

    async def test_thousands_separator(self):
        # The separator is part of the number, not a prefix left in front of it.
        self.assertEqual(
            await expand_percentages()("1,500%", "*"), "one thousand, five hundred percent"
        )
        self.assertEqual(
            await expand_percentages()("12,500%", "*"), "twelve thousand, five hundred percent"
        )
        self.assertEqual(await expand_percentages()("1,000,000%", "*"), "one million percent")
        self.assertEqual(
            await expand_percentages()("1,234.5%", "*"),
            "one thousand, two hundred and thirty-four point five percent",
        )
        # A long number without a separator is still read whole.
        self.assertEqual(await expand_percentages()("1000%", "*"), "one thousand percent")

    async def test_fraction_read_as_quantity_by_default(self):
        # By default a decimal is a quantity, so trailing zeros are not spoken.
        self.assertEqual(await expand_percentages()("1.10%", "*"), "one point one percent")
        self.assertEqual(await expand_percentages()("1.0%", "*"), "one percent")
        self.assertEqual(await expand_percentages()("0.25%", "*"), "zero point two five percent")

    async def test_deprecated_direct_call_keeps_default_output(self):
        with self.assertWarnsRegex(DeprecationWarning, r"Use `expand_percentages\(\)` instead"):
            result = await expand_percentages("Up 1.0% and 1.10%", "*")
        self.assertEqual(result, "Up one percent and one point one percent")

    async def test_fraction_read_digit_by_digit_with_trailing_zeros(self):
        # Opting in reads every written fraction digit, as expand_numbers does.
        transform = expand_percentages(read_trailing_zeros=True)
        self.assertEqual(await transform("1.10%", "*"), "one point one zero percent")
        self.assertEqual(await transform("1.0%", "*"), "one point zero percent")
        self.assertEqual(await transform("0.25%", "*"), "zero point two five percent")
        self.assertEqual(await transform("50%", "*"), "fifty percent")

    async def test_decimal_without_leading_zero(self):
        # ".5%" is "0.5%", not a stray dot in front of "five percent".
        self.assertEqual(
            await expand_percentages()("a .5% fee", "*"), "a zero point five percent fee"
        )
        self.assertEqual(
            await expand_percentages()("up .25 %", "*"), "up zero point two five percent"
        )
        self.assertEqual(await expand_percentages()("-.5%", "*"), "minus zero point five percent")
        transform = expand_percentages(read_trailing_zeros=True)
        self.assertEqual(await transform(".50%", "*"), "zero point five zero percent")


class TestExpandUnits(unittest.IsolatedAsyncioTestCase):
    async def test_degrees(self):
        # The degree sign was left for the TTS engine, which may skip it.
        self.assertEqual(
            await expand_units("It is 25°C today", "*"), "It is 25 degrees Celsius today"
        )
        self.assertEqual(await expand_units("at 98.6°F", "*"), "at 98.6 degrees Fahrenheit")
        self.assertEqual(await expand_units("72 °F", "*"), "72 degrees Fahrenheit")
        self.assertEqual(await expand_units("1°C warmer", "*"), "1 degree Celsius warmer")
        self.assertEqual(await expand_units("a 90° turn", "*"), "a 90 degrees turn")
        self.assertEqual(await expand_units("1.0°C", "*"), "1.0 degrees Celsius")
        self.assertEqual(await expand_units("72 ° F", "*"), "72 degrees Fahrenheit")
        # Lowercase scale letters are the same units; informal text often uses them.
        self.assertEqual(
            await expand_units("It is 25°c today", "*"), "It is 25 degrees Celsius today"
        )
        self.assertEqual(await expand_units("at 72°f", "*"), "at 72 degrees Fahrenheit")
        self.assertEqual(await expand_units("72 °f", "*"), "72 degrees Fahrenheit")
        self.assertEqual(await expand_units("1°c warmer", "*"), "1 degree Celsius warmer")
        self.assertEqual(await expand_units("72 ° f", "*"), "72 degrees Fahrenheit")
        # A degree sign directly followed by another word is left alone.
        self.assertEqual(await expand_units("40°N", "*"), "40°N")
        # A lowercase "c" that starts a longer word is not a Celsius scale letter.
        self.assertEqual(await expand_units("25°celsius", "*"), "25°celsius")
        # Degrees-minutes coordinates are left alone.
        self.assertEqual(await expand_units("40°30′N", "*"), "40°30′N")

    async def test_range(self):
        # The dash of a range is read as "to", not left between a digit and the unit.
        self.assertEqual(await expand_units("a 5-10km run", "*"), "a 5 to 10 kilometers run")
        self.assertEqual(await expand_units("a 5–10km run", "*"), "a 5 to 10 kilometers run")
        self.assertEqual(await expand_units("20-25°C", "*"), "20 to 25 degrees Celsius")
        self.assertEqual(await expand_units("20–25°C", "*"), "20 to 25 degrees Celsius")
        self.assertEqual(
            await expand_units("2.5 - 3°C overnight", "*"), "2.5 to 3 degrees Celsius overnight"
        )
        self.assertEqual(await expand_units("5 - 10 km", "*"), "5 to 10 kilometers")
        self.assertEqual(await expand_units("5km-10km", "*"), "5 kilometers to 10 kilometers")
        self.assertEqual(
            await expand_units("5°C-10°C", "*"), "5 degrees Celsius to 10 degrees Celsius"
        )
        self.assertEqual(await expand_units("5-10 m/s", "*"), "5 to 10 meters per second")

    async def test_range_lookalikes_unchanged(self):
        # A dash that is not a range between two standalone unit quantities is left alone.
        self.assertEqual(await expand_units("Q3-5km", "*"), "Q3-5 kilometers")
        self.assertEqual(await expand_units("1-2-3km", "*"), "1-2-3 kilometers")
        self.assertEqual(await expand_units("2025-2026", "*"), "2025-2026")
        self.assertEqual(await expand_units("5-10%", "*"), "5-10%")
        self.assertEqual(await expand_units("5-10 people", "*"), "5-10 people")
        # Uneven spacing is a minus sign, not a range, matching expand_percentages.
        self.assertEqual(await expand_units("5km -2km", "*"), "5 kilometers minus 2 kilometers")
        # A "+/-" tolerance is not a minus sign, matching expand_percentages.
        self.assertEqual(
            await expand_units("accurate to +/-0.5°C", "*"),
            "accurate to +/-0.5 degrees Celsius",
        )
        self.assertEqual(await expand_units("+/-2km", "*"), "+/-2 kilometers")
        self.assertEqual(await expand_units("5km/-3km", "*"), "5 kilometers/-3 kilometers")

    async def test_negative(self):
        # A leading minus sign is spoken, not left as a hyphen in front of the unit.
        self.assertEqual(await expand_units("-1°C", "*"), "minus 1 degree Celsius")
        self.assertEqual(await expand_units("-5°C", "*"), "minus 5 degrees Celsius")
        self.assertEqual(await expand_units("−5°C", "*"), "minus 5 degrees Celsius")
        self.assertEqual(
            await expand_units("down -5°C today", "*"), "down minus 5 degrees Celsius today"
        )
        self.assertEqual(await expand_units("(-5°C)", "*"), "(minus 5 degrees Celsius)")
        self.assertEqual(await expand_units("-5km", "*"), "minus 5 kilometers")
        self.assertEqual(await expand_units("-5m", "*"), "minus 5 meters")
        self.assertEqual(await expand_units("-9.8 m/s", "*"), "minus 9.8 meters per second")
        self.assertEqual(await expand_units("-100 km/h", "*"), "minus 100 kilometers per hour")
        # A +/- tolerance is not a minus sign, matching expand_percentages.
        self.assertEqual(await expand_units("+/-0.5°C", "*"), "+/-0.5 degrees Celsius")
        # Negative ranges speak both signs and still read the dash as "to".
        self.assertEqual(await expand_units("-10–-5°C", "*"), "minus 10 to minus 5 degrees Celsius")
        self.assertEqual(await expand_units("−5–10°C", "*"), "minus 5 to 10 degrees Celsius")
        self.assertEqual(
            await expand_units("-5km–-2km", "*"),
            "minus 5 kilometers to minus 2 kilometers",
        )
        # An evenly spaced dash between a number and a unit is a range, as with percentages.
        self.assertEqual(await expand_units("10 - 5km", "*"), "10 to 5 kilometers")
        # A spaced dash after a non-number is a separator, not a minus.
        self.assertEqual(
            await expand_units("Distance - 5km left", "*"), "Distance - 5 kilometers left"
        )
        # A hyphen joined to a preceding word is not a minus.
        self.assertEqual(await expand_units("COVID-19", "*"), "COVID-19")
        # The default VoiceFormatter enables expand_units but not expand_numbers.
        self.assertEqual(
            await VoiceFormatter()("down -5°C today", "*"),
            "down minus 5 degrees Celsius today",
        )

    async def test_rate_written_with_a_slash(self):
        # A unit over time expands as a whole, not just the part before the slash.
        self.assertEqual(
            await expand_units("Limit is 100 km/h", "*"), "Limit is 100 kilometers per hour"
        )
        self.assertEqual(await expand_units("at 50km/h", "*"), "at 50 kilometers per hour")
        self.assertEqual(await expand_units("1 km/h", "*"), "1 kilometer per hour")
        self.assertEqual(
            await expand_units("wind at 9.8 m/s", "*"), "wind at 9.8 meters per second"
        )
        self.assertEqual(await expand_units("5m/s", "*"), "5 meters per second")
        self.assertEqual(await expand_units("100 KM/H", "*"), "100 kilometers per hour")
        self.assertEqual(await expand_units("80 km/hr", "*"), "80 kilometers per hour")
        self.assertEqual(await expand_units("80 km/hour", "*"), "80 kilometers per hour")
        self.assertEqual(await expand_units("30 ft/s", "*"), "30 feet per second")
        self.assertEqual(await expand_units("5m/sec", "*"), "5 meters per second")
        self.assertEqual(await expand_units("2 L/min", "*"), "2 liters per minute")
        self.assertEqual(await expand_units("100 MB/s", "*"), "100 megabytes per second")
        # Spaces around the slash are the same rate, not a unit left next to "/ h".
        self.assertEqual(
            await expand_units("Limit is 100 km / h", "*"), "Limit is 100 kilometers per hour"
        )
        self.assertEqual(await expand_units("at 50km / h", "*"), "at 50 kilometers per hour")
        self.assertEqual(await expand_units("80 km/ h", "*"), "80 kilometers per hour")
        self.assertEqual(await expand_units("80 km /h", "*"), "80 kilometers per hour")
        self.assertEqual(
            await expand_units("wind at 9.8 m / s", "*"), "wind at 9.8 meters per second"
        )
        self.assertEqual(await expand_units("5 m / sec", "*"), "5 meters per second")
        self.assertEqual(await expand_units("2 L / min", "*"), "2 liters per minute")
        self.assertEqual(await expand_units("100 MB / s", "*"), "100 megabytes per second")

    async def test_pounds_written_as_lbs(self):
        self.assertEqual(await expand_units("It weighs 10 lbs", "*"), "It weighs 10 pounds")
        self.assertEqual(await expand_units("a 25lbs bag", "*"), "a 25 pounds bag")
        self.assertEqual(await expand_units("2.5 LBS", "*"), "2.5 pounds")
        self.assertEqual(await expand_units("1 lbs", "*"), "1 pound")
        self.assertEqual(await expand_units("10 lb", "*"), "10 pounds")

    async def test_km(self):
        result = await expand_units("5km away", "*")
        self.assertIn("kilometers", result)

    async def test_mph(self):
        result = await expand_units("60mph speed", "*")
        self.assertIn("miles per hour", result)

    async def test_gb(self):
        result = await expand_units("2GB file", "*")
        self.assertIn("gigabytes", result)

    async def test_no_match_unchanged(self):
        result = await expand_units("Hello world", "*")
        self.assertEqual(result, "Hello world")

    async def test_ambiguous_in_preposition_not_expanded(self):
        """'in' as a preposition after a number must not be treated as inches."""
        result = await expand_units("1 in 5 people", "*")
        self.assertNotIn("inches", result)
        self.assertEqual(result, "1 in 5 people")

    async def test_ambiguous_in_ratio_not_expanded(self):
        """'9 in 10 dentists' must not expand 'in' to 'inches'."""
        result = await expand_units("9 in 10 dentists recommend it", "*")
        self.assertNotIn("inches", result)

    async def test_ambiguous_m_not_expanded_as_meters(self):
        """'m' alone after a number is highly ambiguous and must not be auto-expanded."""
        result = await expand_units("1 m people voted", "*")
        self.assertNotIn("meters", result)

    async def test_ambiguous_g_not_expanded_as_grams(self):
        """'g' standing alone in prose must not expand to 'grams'."""
        result = await expand_units("1 g of something", "*")
        self.assertNotIn("grams", result)

    async def test_ambiguous_uppercase_not_expanded(self):
        """Uppercase 'M' and 'G' after a number are not meters or grams."""
        self.assertEqual(await expand_units("We raised $5M", "*"), "We raised $5M")
        self.assertEqual(await expand_units("10M downloads", "*"), "10M downloads")
        self.assertEqual(await expand_units("Works on 5G networks", "*"), "Works on 5G networks")

    async def test_ambiguous_lowercase_and_liter_symbol_expanded(self):
        self.assertEqual(await expand_units("Run 5m", "*"), "Run 5 meters")
        self.assertEqual(await expand_units("Add 200g of flour", "*"), "Add 200 grams of flour")
        self.assertEqual(await expand_units("Buy 2L of milk", "*"), "Buy 2 liters of milk")

    async def test_duration(self):
        # After hours or before seconds, "m" is minutes rather than meters.
        cases = {
            "Your flight takes 1h 30m.": "Your flight takes 1 hour 30 minutes.",
            "a 1h30m flight": "a 1 hour 30 minutes flight",
            "about 1 h 30 m": "about 1 hour 30 minutes",
            "1h 30min": "1 hour 30 minutes",
            "1hr 1m or 2 Hours 5m": "1 hour 1 minute or 2 hours 5 minutes",
            "Uptime is 1,234h 56m": "Uptime is 1,234 hours 56 minutes",
            "He finished in 2h 0m 35s": "He finished in 2 hours 0 minutes 35 seconds",
            "a 3m12.5s song": "a 3 minutes 12.5 seconds song",
            "Hold for 5m 30 seconds": "Hold for 5 minutes 30 seconds",
            "a 5m 1 Second delay": "a 5 minutes 1 Second delay",
            "Hold it for 1 min 30 s": "Hold it for 1 minute 30 seconds",
            "1h 15m – 1h 30m": "1 hour 15 minutes to 1 hour 30 minutes",
            "a pace of 4m 30s/km": "a pace of 4 minutes 30 seconds/km",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), expected)

    async def test_duration_lookalikes(self):
        # Anywhere else "m" is meters, and a lone "2h" or "90s" is left as written.
        cases = {
            "The pool is 45m long": "The pool is 45 meters long",
            "Sprint 100m 12s flat": "Sprint 100 meters 12s flat",
            "Swim 50m 90s rest": "Swim 50 meters 90s rest",
            "Walk 1 hour 500m north": "Walk 1 hour 500 meters north",
            "It climbs 2.5m 10s after takeoff": "It climbs 2.5 meters 10s after takeoff",
            "In 24h 30mm of rain fell": "In 24h 30 millimeters of rain fell",
            "After 1h 5m/s winds": "After 1h 5 meters per second winds",
            "In 24h 10m users joined": "In 24h 10m users joined",
            "In 2H 30M units shipped": "In 2H 30M units shipped",
            "2h-3h, 90s, 1h/day": "2h-3h, 90s, 1h/day",
            "Team 5 HR 30m budget": "Team 5 HR 30 meters budget",
            "a 1 hour 30 minute flight": "a 1 hour 30 minute flight",
            "Run 30m 90 seconds apart": "Run 30 meters 90 seconds apart",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), expected)

    async def test_decimal_without_leading_zero(self):
        # ".1km" is "0.1km": a decimal, so the unit takes the plural.
        cases = {
            "only .1km left": "only 0.1 kilometers left",
            ".5 kg of flour": "0.5 kilograms of flour",
            "-.5°C": "minus 0.5 degrees Celsius",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), expected)


class TestExpandUnitsSingular(unittest.IsolatedAsyncioTestCase):
    """A quantity of exactly one takes the singular form of the unit."""

    async def test_singular_forms(self):
        cases = {
            "Only 1km left": "Only 1 kilometer left",
            "Only 1mi left": "Only 1 mile left",
            "Only 1ft left": "Only 1 foot left",
            "Only 1in left": "Only 1 inch left",
            "Only 1lb left": "Only 1 pound left",
            "Only 1gb left": "Only 1 gigabyte left",
            "Only 1mph left": "Only 1 mile per hour left",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), expected)

    async def test_singular_with_space(self):
        result = await expand_units("1 km away", "*")
        self.assertEqual(result, "1 kilometer away")

    async def test_plural_forms_kept(self):
        cases = {
            "5km away": "5 kilometers away",
            "0.5 mi away": "0.5 miles away",
            "21 lb of flour": "21 pounds of flour",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), expected)

    async def test_decimal_one_is_plural(self):
        """A decimal such as "1.0" reads as plural in speech, unlike a bare "1"."""
        result = await expand_units("1.0km away", "*")
        self.assertEqual(result, "1.0 kilometers away")

    async def test_invariant_units_unchanged(self):
        """Units whose singular and plural forms match expand identically."""
        self.assertEqual(await expand_units("1hz tone", "*"), "1 hertz tone")
        self.assertEqual(await expand_units("3 GHz processor", "*"), "3 gigahertz processor")


class TestExpandUnitsUnambiguous(unittest.IsolatedAsyncioTestCase):
    """Units that are unambiguous even with a space before them should still expand."""

    async def test_km_with_space(self):
        result = await expand_units("5 km away", "*")
        self.assertIn("kilometers", result)

    async def test_mph_with_space(self):
        result = await expand_units("60 mph speed limit", "*")
        self.assertIn("miles per hour", result)

    async def test_ghz_with_space(self):
        result = await expand_units("3 GHz processor", "*")
        self.assertIn("gigahertz", result)

    async def test_informal_plurals(self):
        # "lbs" is a plural abbreviation and reads as pounds, so the metric and
        # time ones should read the same way rather than being left for the TTS.
        self.assertEqual(await expand_units("The bag is 20 kgs", "*"), "The bag is 20 kilograms")
        self.assertEqual(await expand_units("It is 5kms away", "*"), "It is 5 kilometers away")
        self.assertEqual(await expand_units("Give me 5 mins", "*"), "Give me 5 minutes")
        self.assertEqual(await expand_units("Wait 30 secs", "*"), "Wait 30 seconds")
        self.assertEqual(await expand_units("5 hrs later", "*"), "5 hours later")

    async def test_time_abbreviations(self):
        # These exist only as the thing after a slash ("5 km/h"), so a bare
        # "30 sec" was left unexpanded.
        self.assertEqual(await expand_units("in 30 sec", "*"), "in 30 seconds")
        self.assertEqual(await expand_units("in 5 min", "*"), "in 5 minutes")
        self.assertEqual(await expand_units("in 2 hr", "*"), "in 2 hours")

    async def test_time_abbreviation_keeps_rate_reading(self):
        # Adding the bare forms must not change how a rate is read.
        self.assertEqual(await expand_units("at 5 km/h", "*"), "at 5 kilometers per hour")
        self.assertEqual(await expand_units("at 10 m/s", "*"), "at 10 meters per second")

    async def test_plural_abbreviation_is_still_one_quantity(self):
        self.assertEqual(await expand_units("a 5-10kgs bag", "*"), "a 5 to 10 kilograms bag")
        self.assertEqual(await expand_units("1 kgs left", "*"), "1 kilogram left")

    async def test_time_abbreviations_not_read_inside_words(self):
        for text in ("5 minor issues", "3 seconds", "2 hours", "1 in 5", "5 minimum", "7 section"):
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), text)

    async def test_time_abbreviations_in_rates(self):
        self.assertEqual(await expand_units("5 kms/h", "*"), "5 kilometers per hour")
        self.assertEqual(await expand_units("30 sec/min", "*"), "30 seconds per minute")

    async def test_time_abbreviation_singular_and_case(self):
        self.assertEqual(await expand_units("1 min left", "*"), "1 minute left")
        self.assertEqual(await expand_units("1 hr", "*"), "1 hour")
        self.assertEqual(await expand_units("5 Mins", "*"), "5 minutes")
        self.assertEqual(await expand_units("2.5 hrs", "*"), "2.5 hours")

    async def test_all_caps_time_abbreviations_left_as_acronyms(self):
        for text in (
            "Please see the Q3 HR report.",
            "Call our 24/7 HR helpline.",
            "Read the 2024 SEC filing.",
            "the 2025 MIN number",
            "Open 24 HRS",
            "Wait 10 MINS",
            "5 SECS",
            "30 SEC/MIN",
        ):
            with self.subTest(text=text):
                self.assertEqual(await expand_units(text, "*"), text)


class TestEmailToSpeech(unittest.IsolatedAsyncioTestCase):
    async def test_simple_email(self):
        result = await email_to_speech("user@example.com", "*")
        self.assertIn("at", result)
        self.assertNotIn("@", result)

    async def test_dot_expanded(self):
        result = await email_to_speech("user@example.com", "*")
        self.assertIn("dot", result)

    async def test_embedded_in_sentence(self):
        result = await email_to_speech("Email user@example.com today", "*")
        self.assertIn("at", result)
        self.assertIn("Email", result)


class TestVoiceFormatter(unittest.IsolatedAsyncioTestCase):
    async def test_default_strips_markdown(self):
        formatter = VoiceFormatter()
        result = await formatter("**Hello** world", "*")
        self.assertNotIn("**", result)
        self.assertIn("Hello", result)

    async def test_disabled_option_skipped(self):
        formatter = VoiceFormatter(strip_markdown=False)
        result = await formatter("**Hello**", "*")
        self.assertIn("**", result)

    async def test_strip_urls_passthrough(self):
        text = "See [the docs](https://example.com/docs) here."
        stripped = await VoiceFormatter()(text, "*")
        kept = await VoiceFormatter(strip_urls=False)(text, "*")
        self.assertEqual(stripped, "See the docs here.")
        self.assertIn("https://example.com/docs", kept)

    async def test_custom_replacements_applied(self):
        formatter = VoiceFormatter(
            strip_markdown=False,
            expand_phone_numbers=False,
            normalize_acronyms=False,
            expand_currency=False,
            expand_percentages=False,
            expand_units=False,
            email_to_speech=False,
            normalize_dates=False,
            custom_replacements=[(r"\bDr\.", "Doctor")],
        )
        result = await formatter("Dr. Smith", "*")
        self.assertIn("Doctor", result)

    async def test_all_disabled_no_change(self):
        formatter = VoiceFormatter(
            strip_markdown=False,
            expand_phone_numbers=False,
            normalize_acronyms=False,
            expand_currency=False,
            expand_percentages=False,
            expand_units=False,
            email_to_speech=False,
            normalize_dates=False,
            expand_numbers=False,
        )
        text = "Hello world"
        result = await formatter(text, "*")
        self.assertEqual(result, text)

    async def test_expand_numbers_enabled(self):
        formatter = VoiceFormatter(expand_numbers=True, number_digit_cutoff=2025)
        self.assertIn("forty-two", await formatter("Room 42", "*"))

    async def test_percentage_trailing_zeros(self):
        self.assertIn("one percent", await VoiceFormatter()("Up 1.0%", "*"))
        formatter = VoiceFormatter(percentage_trailing_zeros=True)
        self.assertIn("one point zero percent", await formatter("Up 1.0%", "*"))

    async def test_all_caps_email_not_mangled_by_acronym_expander(self):
        # email_to_speech must run before normalize_acronyms so all-caps addresses
        # like USER@EXAMPLE.COM are detected before letters are spaced out.
        formatter = VoiceFormatter()
        result = await formatter("Contact USER@EXAMPLE.COM today", "*")
        self.assertIn("at", result)
        self.assertNotIn("@", result)

    async def test_uppercase_unit_not_broken_by_acronym_expander(self):
        # expand_units must run before normalize_acronyms so "100 MB" is expanded
        # to "100 megabytes" before "MB" gets letter-spaced to "M B".
        formatter = VoiceFormatter()
        result = await formatter("100 MB file", "*")
        self.assertIn("megabytes", result)
        self.assertNotIn("M B", result)


class TestExpandCurrency(unittest.IsolatedAsyncioTestCase):
    async def test_dollars_and_cents(self):
        result = await expand_currency("Your balance is $42.50", "*")
        self.assertIn("forty-two dollars", result)
        self.assertIn("fifty cents", result)
        self.assertNotIn("$", result)

    async def test_singular_unit(self):
        # "$1" -> "one dollar" (singular), not "one dollars".
        self.assertEqual(await expand_currency("$1", "*"), "one dollar")

    async def test_singular_subunit(self):
        # "£1.01" -> singular pound + singular penny.
        result = await expand_currency("£1.01", "*")
        self.assertIn("one pound", result)
        self.assertIn("one penny", result)

    async def test_zero_cents_omitted(self):
        # A ".00" fraction must not produce "and zero cents".
        result = await expand_currency("$5.00", "*")
        self.assertIn("five dollars", result)
        self.assertNotIn("cent", result)

    async def test_subunit_less_currency_drops_fraction(self):
        # Yen has no subunit, so the fractional part is dropped.
        result = await expand_currency("¥500.50", "*")
        self.assertIn("five hundred yen", result)
        self.assertNotIn("cent", result)

    async def test_thousands_separator(self):
        result = await expand_currency("$1,000", "*")
        self.assertIn("one thousand dollars", result)
        self.assertNotIn("1,000", result)

    async def test_multi_digit_without_separator(self):
        # Regression: 4+ digit amounts without commas must capture the full integer.
        # The integer group needs a \b so the regex backtracks onto the \d+ branch
        # instead of matching only the first 3 digits and leaving a stray digit.
        self.assertEqual(await expand_currency("$1000", "*"), "one thousand dollars")
        result = await expand_currency("$1000.50", "*")
        self.assertIn("one thousand dollars", result)
        self.assertIn("fifty cents", result)

    async def test_extra_fractional_digits_not_leaked(self):
        # Regression: a fraction with 3+ digits must be fully consumed by the match,
        # read to cent precision, with no stray digit glued onto the subunit word.
        result = await expand_currency("The item costs $5.500 today", "*")
        self.assertEqual(result, "The item costs five dollars and fifty cents today")
        self.assertNotIn("cents0", result)
        # Sub-cent precision is dropped (read like a 2-digit amount), not spoken.
        self.assertEqual(await expand_currency("$3.567", "*"), "three dollars and fifty-six cents")
        self.assertEqual(await expand_currency("£1.999", "*"), "one pound and ninety-nine pence")

    async def test_sub_cent_amount_not_read_as_zero(self):
        # A price under one cent has no whole cents, so it is read digit by digit
        # rather than as "zero dollars". Per-minute and per-token rates look like this.
        self.assertEqual(
            await expand_currency("Calls are $0.0085 per minute", "*"),
            "Calls are zero point zero zero eight five dollars per minute",
        )
        self.assertEqual(await expand_currency("$0.005", "*"), "zero point zero zero five dollars")
        self.assertEqual(await expand_currency("€0.001", "*"), "zero point zero zero one euros")
        # An amount of a cent or more keeps the cent reading, and zero stays zero.
        self.assertEqual(await expand_currency("$0.015", "*"), "zero dollars and one cent")
        self.assertEqual(await expand_currency("$0.000", "*"), "zero dollars")
        # Longer fractions and trailing zeros follow the scaled-amount reading.
        self.assertEqual(
            await expand_currency("$0.00849", "*"), "zero point zero zero eight four nine dollars"
        )
        self.assertEqual(await expand_currency("$0.0050", "*"), "zero point zero zero five dollars")
        # The same holds with a whole part: the sub-cent remainder is not dropped.
        self.assertEqual(await expand_currency("$1.005", "*"), "one point zero zero five dollars")

    async def test_scaled_amount_drops_trailing_zeros(self):
        # "$2.50 million" is two and a half million, so the zero is not read out.
        self.assertEqual(
            await expand_currency("We raised $2.50 million", "*"),
            "We raised two point five million dollars",
        )
        self.assertEqual(
            await expand_currency("$1.50 billion", "*"), "one point five billion dollars"
        )
        self.assertEqual(await expand_currency("$1.0 million", "*"), "one million dollars")
        # A zero inside the fraction is content and stays read.
        self.assertEqual(
            await expand_currency("$2.05 million", "*"), "two point zero five million dollars"
        )

    async def test_abbreviated_scale_after_amount(self):
        # "$2.5m" used to read "two dollars and fifty centsm", and "$5m" was left
        # for expand_units to turn into "$5 meters" in the full formatter.
        self.assertEqual(
            await expand_currency("They raised $2.5m", "*"),
            "They raised two point five million dollars",
        )
        self.assertEqual(
            await expand_currency("a $1.5bn deal", "*"), "a one point five billion dollars deal"
        )
        self.assertEqual(await expand_currency("$5m", "*"), "five million dollars")
        self.assertEqual(await expand_currency("$500k", "*"), "five hundred thousand dollars")
        self.assertEqual(await expand_currency("$3B", "*"), "three billion dollars")
        self.assertEqual(await expand_currency("£3.5mn", "*"), "three point five million pounds")
        self.assertEqual(await expand_currency("$1T", "*"), "one trillion dollars")
        self.assertEqual(
            await VoiceFormatter()("raised $5m last year", "*"),
            "raised five million dollars last year",
        )

    async def test_ten_digit_amount_is_not_read_as_a_phone_number(self):
        # The phone transform runs before the currency one, so it must leave the amount whole.
        self.assertEqual(
            await VoiceFormatter()("The budget is $2500000000.", "*"),
            "The budget is two billion, five hundred million dollars.",
        )

    async def test_amount_followed_by_other_letters_is_left_alone(self):
        # An unrecognised suffix is not a scale, and the amount is not read as cents.
        self.assertEqual(await expand_currency("$1.5x", "*"), "$1.5x")
        self.assertEqual(await expand_currency("$5mo", "*"), "$5mo")

    async def test_currency_code_stays_apart_from_the_amount(self):
        # "US$5" used to expand to "USfive dollars".
        self.assertEqual(await expand_currency("US$5", "*"), "US five dollars")
        self.assertEqual(await expand_currency("CAD$10", "*"), "CAD ten dollars")
        # A symbol with no code before it is unchanged.
        self.assertEqual(await expand_currency(" pay $5", "*"), " pay five dollars")

    async def test_scale_word_after_amount(self):
        # "$2.5 billion" is two and a half billion dollars, not two dollars and
        # fifty cents followed by a stray "billion".
        self.assertEqual(
            await expand_currency("Revenue hit $2.5 billion last year", "*"),
            "Revenue hit two point five billion dollars last year",
        )
        self.assertEqual(
            await expand_currency("We raised $5 million", "*"), "We raised five million dollars"
        )
        self.assertEqual(await expand_currency("$1 million", "*"), "one million dollars")
        self.assertEqual(
            await expand_currency("€3.25 Trillion", "*"), "three point two five trillion euros"
        )
        self.assertEqual(await expand_currency("¥40 thousand", "*"), "forty thousand yen")

    async def test_leading_minus_is_read_as_minus(self):
        # "-$5" used to expand to "-five dollars", leaving a bare hyphen that
        # TTS often skips or reads as "dash". A Unicode minus is the same.
        self.assertEqual(await expand_currency("-$5", "*"), "minus five dollars")
        self.assertEqual(
            await expand_currency("Your balance is -$2.50", "*"),
            "Your balance is minus two dollars and fifty cents",
        )
        self.assertEqual(await expand_currency("−€3", "*"), "minus three euros")
        self.assertEqual(await expand_currency("(-$5)", "*"), "(minus five dollars)")
        # A spaced hyphen is a dash separator, not a minus sign.
        self.assertEqual(
            await expand_currency("Latte - $4.50", "*"), "Latte - four dollars and fifty cents"
        )
        self.assertEqual(
            await VoiceFormatter()("charged -$5 last month", "*"),
            "charged minus five dollars last month",
        )

    async def test_indian_digit_grouping(self):
        # Rupee amounts are usually written with lakh/crore grouping (two-digit
        # groups before the last three digits); the whole amount must be read.
        self.assertEqual(
            await expand_currency("The premium is ₹1,00,000 per year", "*"),
            "The premium is one hundred thousand rupees per year",
        )
        self.assertEqual(
            await expand_currency("₹2,50,000.50", "*"),
            "two hundred and fifty thousand rupees and fifty paise",
        )
        self.assertEqual(
            await expand_currency("₹1,23,45,678", "*"),
            "twelve million, three hundred and forty-five thousand, six hundred and seventy-eight rupees",
        )

    async def test_thousands_grouping_unchanged(self):
        self.assertEqual(
            await expand_currency("$1,234,567", "*"),
            "one million, two hundred and thirty-four thousand, five hundred and sixty-seven dollars",
        )

    async def test_indian_digit_grouping_with_scale_word(self):
        self.assertEqual(
            await expand_currency("₹12,34,567m", "*"),
            "one million, two hundred and thirty-four thousand, five hundred and sixty-seven million rupees",
        )

    async def test_indian_scale_words(self):
        # Lakh and crore scale the amount the way thousand/million/billion do;
        # left unread they are glued after the unit ("two rupees crore").
        self.assertEqual(await expand_currency("₹2 crore", "*"), "two crore rupees")
        self.assertEqual(await expand_currency("₹1.5 crore", "*"), "one point five crore rupees")
        self.assertEqual(await expand_currency("₹5 lakh", "*"), "five lakh rupees")
        self.assertEqual(await expand_currency("₹2.5 lakh", "*"), "two point five lakh rupees")

    async def test_indian_scale_words_are_spoken_singular(self):
        # Indian English says "five lakh rupees", never "five lakhs rupees".
        self.assertEqual(await expand_currency("₹5 lakhs", "*"), "five lakh rupees")
        self.assertEqual(await expand_currency("₹2 crores", "*"), "two crore rupees")
        self.assertEqual(await expand_currency("₹2.5 lac", "*"), "two point five lakh rupees")

    async def test_indian_scale_abbreviation(self):
        self.assertEqual(await expand_currency("₹1.5cr", "*"), "one point five crore rupees")

    async def test_stacked_scale_words(self):
        # Large Indian amounts stack scales: a lakh crore is 10^12.
        self.assertEqual(
            await expand_currency("₹1.5 lakh crore", "*"), "one point five lakh crore rupees"
        )
        self.assertEqual(
            await expand_currency("₹45 lakh crores", "*"), "forty-five lakh crore rupees"
        )
        self.assertEqual(
            await expand_currency("₹5 lakh crorepati", "*"), "five lakh rupees crorepati"
        )

    async def test_scale_word_with_lookalike_letters(self):
        # IGNORECASE matches "ſ" as "s": the word is a scale the table doesn't name.
        self.assertEqual(await expand_currency("$5 thouſand", "*"), "five thouſand dollars")

    async def test_indian_scale_word_in_a_sentence(self):
        self.assertEqual(
            await expand_currency("The flat costs ₹1.5 crore in Pune.", "*"),
            "The flat costs one point five crore rupees in Pune.",
        )

    async def test_scale_word_must_be_a_word(self):
        # A word that merely starts with a scale name is not a scale.
        self.assertEqual(await expand_currency("₹5 lakeside", "*"), "five rupees lakeside")

    async def test_amount_without_leading_zero(self):
        # "$.99" is "$0.99": it is read like any other amount, not left as written.
        cases = {
            "Only $.99 today": "Only zero dollars and ninety-nine cents today",
            "£.50": "zero pounds and fifty pence",
            "-$.25": "minus zero dollars and twenty-five cents",
            "$.0085 per minute": "zero point zero zero eight five dollars per minute",
            "$.5m": "zero point five million dollars",
            # A dotted sequence after the symbol is still not an amount.
            "$.1.2": "$.1.2",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_currency(text, "*"), expected)

    async def test_range(self):
        self.assertEqual(await expand_currency("$10-$20", "*"), "ten dollars to twenty dollars")
        self.assertEqual(await expand_currency("€5–€8", "*"), "five euros to eight euros")
        self.assertEqual(
            await expand_currency("$150 - $200 a night", "*"),
            "one hundred and fifty dollars to two hundred dollars a night",
        )
        self.assertEqual(await expand_currency("$10 -$5", "*"), "ten dollars minus five dollars")
        self.assertEqual(await expand_currency("$10–$20", "*"), "ten dollars to twenty dollars")
        self.assertEqual(
            await expand_currency("$10k-$20k", "*"),
            "ten thousand dollars to twenty thousand dollars",
        )
        self.assertEqual(
            await expand_currency("₹1,00,000-₹2,00,000", "*"),
            "one hundred thousand rupees to two hundred thousand rupees",
        )
        self.assertEqual(
            await VoiceFormatter()("$10-$20 or 5-10%", "*"),
            "ten dollars to twenty dollars or 5 to ten percent",
        )

    async def test_range_with_one_symbol(self):
        cases = {
            "$10-20": "ten dollars to twenty dollars",
            "€5–8 each": "five euros to eight euros each",
            "$1.50-2.50": "one dollar and fifty cents to two dollars and fifty cents",
            "$5M-10M": "five million dollars to ten million dollars",
            "$500k-1M": "five hundred thousand dollars to one million dollars",
            # A scale written once applies to both amounts.
            "$20-30 million": "twenty million dollars to thirty million dollars",
            "$2-3bn": "two billion dollars to three billion dollars",
            "₹2-3 lakh crore": "two lakh crore rupees to three lakh crore rupees",
            "Rs 10-20": "ten rupees to twenty rupees",
            # The second number is not a price.
            "$10-20%": "ten dollars-20%",
            "$50-3-day pass": "fifty dollars-3-day pass",
            "$5–30–day pass": "five dollars–30–day pass",
            "$3-4 million-a-year": "three dollars-4 million-a-year",
            "$99-12 month plan": "ninety-nine dollars-12 month plan",
            "$50 - 2 nights": "fifty dollars - 2 nights",
            "$100-2026-01-05": "one hundred dollars-2026-01-05",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await expand_currency(text, "*"), expected)
        self.assertEqual(
            await VoiceFormatter()("It costs $10-20 a month", "*"),
            "It costs ten dollars to twenty dollars a month",
        )

    async def test_currency_codes(self):
        # "Rs" is how Indian amounts are written when no symbol is available.
        self.assertEqual(await expand_currency("Rs 500", "*"), "five hundred rupees")
        self.assertEqual(await expand_currency("Rs. 500", "*"), "five hundred rupees")
        self.assertEqual(await expand_currency("Rs.500", "*"), "five hundred rupees")

    async def test_currency_code_scales_and_subunits(self):
        self.assertEqual(await expand_currency("Rs 2 crore", "*"), "two crore rupees")
        self.assertEqual(await expand_currency("Rs 2.5 lakh", "*"), "two point five lakh rupees")
        self.assertEqual(await expand_currency("Rs 42.50", "*"), "forty-two rupees and fifty paise")

    async def test_currency_code_must_start_a_word(self):
        # A code is case-sensitive and must not start inside a word: "RS232 port",
        # "Audi RS3" and "cars" all keep their letters, not rupees.
        for text in (
            "cars 500",
            "Mrs 500",
            "Audi RS3 costs more",
            "RS232 port",
            "RS 500",
            "rs 500",
        ):
            with self.subTest(text=text):
                self.assertEqual(await expand_currency(text, "*"), text)

    async def test_currency_code_range_and_minus(self):
        self.assertEqual(await expand_currency("Rs 10-Rs 20", "*"), "ten rupees to twenty rupees")
        self.assertEqual(await expand_currency("-Rs 5", "*"), "minus five rupees")
        self.assertEqual(await expand_currency("-Rs 500", "*"), "minus five hundred rupees")
        # A code that only starts a word ("-Rsvp") or the wrong case ("-RS") is not a
        # negative amount.
        self.assertEqual(await expand_currency("-Rsvp now", "*"), "-Rsvp now")
        self.assertEqual(await expand_currency("-RS 500", "*"), "-RS 500")


class TestNormalizeDates(unittest.IsolatedAsyncioTestCase):
    async def test_iso_date(self):
        result = await normalize_dates("Meeting on 2023-05-10", "*")
        self.assertIn("May 10th", result)
        self.assertIn("twenty-three", result)  # year expanded to words
        self.assertNotIn("2023-05-10", result)

    async def test_us_date_slash(self):
        result = await normalize_dates("Meeting on 05/10/2023", "*")
        self.assertIn("May 10th", result)
        self.assertNotIn("05/10/2023", result)

    async def test_us_date_dash(self):
        result = await normalize_dates("Meeting on 05-10-2023", "*")
        self.assertIn("May 10th", result)
        self.assertNotIn("05-10-2023", result)

    async def test_invalid_date_unchanged(self):
        # An out-of-range month/day makes datetime() raise, so the text passes
        # through unchanged — checked for both the ISO and US replacement paths.
        iso = "Order 2023-13-45 shipped"
        self.assertEqual(await normalize_dates(iso, "*"), iso)
        us = "Due 13/45/2023 now"
        self.assertEqual(await normalize_dates(us, "*"), us)

    async def test_ordinal_teens_use_th(self):
        # 11/12/13 take the "th" suffix, not st/nd/rd.
        self.assertIn("11th", await normalize_dates("2023-05-11", "*"))
        self.assertIn("12th", await normalize_dates("2023-05-12", "*"))
        self.assertIn("13th", await normalize_dates("2023-05-13", "*"))

    async def test_ordinal_suffixes(self):
        self.assertIn("1st", await normalize_dates("2023-05-01", "*"))
        self.assertIn("21st", await normalize_dates("2023-05-21", "*"))
        self.assertIn("2nd", await normalize_dates("2023-05-02", "*"))
        self.assertIn("3rd", await normalize_dates("2023-05-03", "*"))

    async def test_year_is_read_as_a_year(self):
        # A year is spoken the way a date is said aloud, not as a cardinal
        # quantity ("one thousand, nine hundred and ninety-nine").
        self.assertEqual(
            await normalize_dates("Born on 1999-03-05", "*"),
            "Born on March 5th, nineteen ninety-nine",
        )
        self.assertEqual(
            await normalize_dates("Due 07/04/1905", "*"),
            "Due July 4th, nineteen oh-five",
        )
        self.assertEqual(
            await normalize_dates("Meeting on 2023-05-10", "*"),
            "Meeting on May 10th, twenty twenty-three",
        )
        self.assertEqual(
            await normalize_dates("Launch on 2005-01-02", "*"),
            "Launch on January 2nd, two thousand and five",
        )

    async def test_month_is_english_under_non_english_locale(self):
        # The month must stay English even when LC_TIME is a non-English locale,
        # to match the hardcoded-English year and ordinal suffix.
        saved = locale.setlocale(locale.LC_TIME)
        try:
            locale.setlocale(locale.LC_TIME, "de_DE.UTF-8")
        except locale.Error:
            self.skipTest("de_DE.UTF-8 locale not available")
        try:
            result = await normalize_dates("Meeting on 2023-05-10", "*")
        finally:
            locale.setlocale(locale.LC_TIME, saved)
        self.assertIn("May 10th", result)
        self.assertNotIn("Mai", result)


class TestExpandNumbers(unittest.IsolatedAsyncioTestCase):
    async def test_leading_minus_is_read_as_minus(self):
        transform = expand_numbers(digit_cutoff=2025)
        self.assertEqual(await transform("-5", "*"), "minus five")
        self.assertEqual(await transform("(-5)", "*"), "(minus five)")
        self.assertEqual(
            await transform("It is -5 outside and -2.5 inside", "*"),
            "It is minus five outside and minus two point five inside",
        )
        self.assertEqual(await transform("−3", "*"), "minus three")
        self.assertEqual(await transform("-2026", "*"), "minus 2 0 2 6")

    async def test_hyphen_between_numbers_is_kept(self):
        transform = expand_numbers(digit_cutoff=None)
        for text in ("5-10", "555-1234", "2024-01-05", "COVID-19", "10 - 5"):
            with self.subTest(text=text):
                self.assertNotIn("minus", await transform(text, "*"))
        self.assertEqual(await transform("5-10", "*"), "five-ten")
        self.assertEqual(await transform("10 - 5", "*"), "ten - five")
        self.assertEqual(await transform("COVID-19", "*"), "COVID-nineteen")

    async def test_below_cutoff_expands_to_words(self):
        result = await expand_numbers(digit_cutoff=2025)("Room 42", "*")
        self.assertIn("forty-two", result)

    async def test_above_cutoff_read_digit_by_digit(self):
        result = await expand_numbers(digit_cutoff=2025)("opens in 2026", "*")
        self.assertIn("2 0 2 6", result)

    async def test_grouped_number_above_cutoff_expands_to_words(self):
        # Thousand separators mark a quantity, so the cutoff for IDs and years doesn't apply.
        transform = expand_numbers(digit_cutoff=2025)
        cases = {
            "5,000 people": "five thousand people",
            "10,000,000": "ten million",
            "12,345.5": "twelve thousand, three hundred and forty-five point five",
            "5000 people": "5 0 0 0 people",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)

    async def test_indian_digit_grouping(self):
        # Indian lakh/crore grouping (2-digit groups before the last 3 digits) must
        # be read as a single quantity, matching expand_currency, rather than split
        # at the first comma ("1,00,000" -> "one,zero").
        transform = expand_numbers(digit_cutoff=2025)
        cases = {
            "1,00,000 people": "one hundred thousand people",
            "2,50,000": "two hundred and fifty thousand",
            "2,50,000.50": "two hundred and fifty thousand point five zero",
            "10,00,000": "one million",
            "1,23,45,678": (
                "twelve million, three hundred and forty-five thousand, six hundred and seventy-eight"
            ),
            "-1,00,000": "minus one hundred thousand",
            "1, 20, 300": "one, twenty, three hundred",
            "1,2,3": "one,two,three",
            "10,20,30": "ten,twenty,thirty",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)
        self.assertEqual(
            await VoiceFormatter(expand_numbers=True)("Population is 1,00,000.", "*"),
            "Population is one hundred thousand.",
        )

    async def test_cutoff_is_inclusive(self):
        # The cutoff uses `>` not `>=`, so a number equal to it is still expanded.
        result = await expand_numbers(digit_cutoff=2025)("2025", "*")
        self.assertIn("thousand", result)
        self.assertNotIn("2 0 2 5", result)

    async def test_decimal_expands(self):
        result = await expand_numbers(digit_cutoff=None)("3.5", "*")
        self.assertIn("three point five", result)

    async def test_none_cutoff_expands_all(self):
        result = await expand_numbers(digit_cutoff=None)("9999", "*")
        self.assertNotIn("9999", result)
        self.assertIn("thousand", result)

    async def test_above_cutoff_decimal_preserves_fraction(self):
        # Integer part above cutoff → digit-by-digit; fraction must not be dropped.
        result = await expand_numbers(digit_cutoff=2025)("3000.5 units", "*")
        self.assertIn("3 0 0 0", result)
        self.assertIn("point", result)
        self.assertIn("5", result)
        self.assertNotIn("3000", result)

    async def test_above_cutoff_multi_digit_fraction(self):
        result = await expand_numbers(digit_cutoff=2025)("2500.75", "*")
        self.assertIn("2 5 0 0", result)
        self.assertIn("point", result)
        self.assertIn("7 5", result)

    async def test_trailing_fractional_zero_is_spoken(self):
        # Every written digit is spoken, trailing zeros included -- the above-cutoff
        # branch reads fractions the same way.
        transform = expand_numbers(digit_cutoff=2025)
        cases = {
            "1.0": "one point zero",
            "1.00": "one point zero zero",
            "2.0": "two point zero",
            "0.50": "zero point five zero",
            "1.10": "one point one zero",
            "10.0": "ten point zero",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)

    async def test_fractions_without_trailing_zeros_unchanged(self):
        # The digit-by-digit reading covers every decimal, not just the ones with a
        # trailing zero.
        transform = expand_numbers(digit_cutoff=None)
        cases = {
            "3.5": "three point five",
            "1.05": "one point zero five",
            "1.25": "one point two five",
            "12.345": "twelve point three four five",
            "5.0001": "five point zero zero zero one",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)

    async def test_dotted_number_sequence_left_alone(self):
        # A version or an IP address is not a decimal. Like expand_currency ("$1.2.3"),
        # leave it whole rather than reading "1.2" as a decimal and keeping ".3".
        transform = expand_numbers(digit_cutoff=None)
        cases = {
            "Update to version 1.2.3 today.": "Update to version 1.2.3 today.",
            "Connect to 192.168.1.1 now": "Connect to 192.168.1.1 now",
            "It costs 3.5.": "It costs three point five.",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)

    async def test_clock_time_left_alone(self):
        # "9:05" read as two numbers becomes "nine:five", which loses the "oh"; TTS
        # engines read a clock time or a ratio correctly as written.
        transform = expand_numbers(digit_cutoff=None)
        cases = {
            "The meeting is at 9:05 today.": "The meeting is at 9:05 today.",
            "Doors open at 12:00.": "Doors open at 12:00.",
            "It ran for 1:30:45": "It ran for 1:30:45",
            "Mix it 3:1 with water": "Mix it 3:1 with water",
            "Step 1: open 2 files": "Step one: open two files",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)

    async def test_decimal_without_leading_zero(self):
        # ".5" is "0.5": the fraction is read as a decimal, not left behind a stray dot.
        transform = expand_numbers(digit_cutoff=2025)
        cases = {
            "a .5 chance": "a zero point five chance",
            "a rate of .25": "a rate of zero point two five",
            "(.75)": "(zero point seven five)",
            "-.5": "minus zero point five",
            # A dotted sequence is still left whole.
            "version 1.2.3": "version 1.2.3",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await transform(text, "*"), expected)


class TestUnitsAndNumbersComposition(unittest.IsolatedAsyncioTestCase):
    """``expand_units`` and ``expand_numbers`` have to agree on decimal quantities.

    ``expand_units`` keeps the plural for a decimal such as "1.0" because it reads as
    "one point zero" in speech, and ``expand_numbers`` runs after it in the default
    ``VoiceFormatter`` order. Both have to spell the decimal out the same way, or the
    composed output is ungrammatical: "one kilometers".
    """

    async def test_decimal_one_agrees_with_plural_unit(self):
        formatter = VoiceFormatter(expand_numbers=True)
        cases = {
            "1.0km left": "one point zero kilometers left",
            "1.0kg of flour": "one point zero kilograms of flour",
            "1.0 mi away": "one point zero miles away",
            "1.00km left": "one point zero zero kilometers left",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await formatter(text, "*"), expected)

    async def test_singular_and_plural_quantities_still_agree(self):
        formatter = VoiceFormatter(expand_numbers=True)
        cases = {
            "1km left": "one kilometer left",
            "2.0km left": "two point zero kilometers left",
            "1.5km left": "one point five kilometers left",
            "1.0hz tone": "one point zero hertz tone",
            ".1km left": "zero point one kilometers left",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(await formatter(text, "*"), expected)


if __name__ == "__main__":
    unittest.main()
