---
name: add-transform-language
description: Add a language to Pipecat's built-in text transforms (numbers, currency, units, dates, times, ordinals, abbreviations) as a SpokenLanguage class checked against CLDR, with its own test file
---

Add a language to the transforms that write words, so `VoiceFormatter` and the transforms it bundles say numbers, amounts, units, dates, times and ordinals the way the language does. A language is a `SpokenLanguage` subclass in `src/pipecat/utils/text/transforms/languages/<code>.py`; the transforms find what to rewrite and ask it how to say it. Read `languages/base.py` first: its class docstring lists what each category needs, and every attribute and method has its own.

`languages/es.py` is the worked example: words as attributes, grammar as overrides, regions in `__init__`. `languages/en.py` is the smallest.

## Arguments

```
/add-transform-language <code> [SOURCE]
```

- `code`: the language's `Language` value (`tr`, `pt`, `de`).
- `SOURCE` (optional): an existing normalizer for the language to match, a package or a repository. Its tests and documented examples become cases (Step 6), and anything it reads that the language can't yet goes in the summary.

## Instructions

### Step 1: Learn how the language writes and says each category

Before writing code, find out, from the language's style guides and, where given, `SOURCE`:

- How it writes numbers (separators, grouping) and says them, including whether a number agrees with its noun (gender, case) and how nouns change after a number (plural forms).
- How it writes and says amounts, percentages ("%18" or "18 %"), units, numeric dates, clock times and ordinals ("3rd", "3.º", "3.").
- Whether suffixes are written after numbers or abbreviations ("EU:n", "5:ssä").
- Which regions differ, and how.
- Whether a library already says numbers in the language well. `num2words` is the default (`cardinal`, `say_ordinal`); check its output, since a supported language may still need an override (num2words may join a language's number words into one).

### Step 2: Write the class, checking its data against CLDR

Copy `languages/es.py` to `languages/<code>.py` and replace Spanish with the language. For the data CLDR, Unicode's locale database, has, take the values from it rather than from memory, through Babel, fetched for this run only (Pipecat doesn't depend on it):

```bash
uv run --with babel==2.17.0 python -c '
from babel import Locale, numbers, units
l = Locale.parse("<code>")
print(numbers.get_decimal_symbol(l), numbers.get_group_symbol(l))  # decimal, group
print(l.percent_formats[None].pattern)  # percent_before when it starts with %
print(l.date_formats["short"].pattern, l.time_formats["short"].pattern)  # day_first, separators
print([l.months["format"]["wide"][m] for m in range(1, 13)])  # month names for say_date
print(l.plural_form.rules)  # plural_category, when it uses more than one and other
for n in (1, 2, 5):
    print(units.format_unit(n, "length-kilometer", length="long", locale=l),
          numbers.get_currency_name("EUR", n, l), numbers.get_currency_symbol("EUR", l))
'
```

- **Units and currencies:** run the last two lookups for each `Unit` and `Currency` the language names. CLDR names units by id (`length-mile`, `mass-kilogram`, `duration-hour`, `speed-kilometer-per-hour`, `angle-degree`) and currencies by ISO code (`USD`, `MXN`, `TRY`). A unit CLDR has no name for comes back as its id ("length-mile"): find the name elsewhere, or leave the unit out.
- **Regions:** run the separator and currency lookups for each regional `Language` value (`Locale.parse("es_MX")`, with `numbers.get_territory_currencies("MX")` for its currency). Every region whose answers differ from the language's needs its own handling in `__init__`.

CLDR's names are written forms, not always what is said: correct them for speech (CLDR may write a rate with a slash, "km/h"), and add subunits and genders, which CLDR doesn't give. CLDR has none of the words a transform reads between numbers (`point`, `minus`, `to`, `percent`, `per`, `cents_joiner`, `email_words`) or the `ordinal_marks`; take those from the language's own sources. Implement `say_date` and `say_time`, and set `categories` to what the language writes, leaving a category out rather than claiming it half done.

### Step 3: Write the grammar as overrides

Override a method only where the language differs from the base class's default. The hooks, by what they change:

| Need | Override |
|---|---|
| Number words, where num2words is wrong or missing | `cardinal` |
| A number agrees with its noun ("una libra") | `count`, and `spell_quantity` to spell numbers before units, decimals included |
| More plural forms than one and other | `plural_category`, with `Noun(few=..., many=...)` |
| A word between a number and its noun ("un millón de euros") | `with_noun` |
| A range's first number differs ("una a dos millas") | `spell_range_start` |
| A range's word depends on the word after the range | `range_word` |
| A range of percentages said whole, the percent word once | `say_percent_range` |
| Amounts with scale words ("2 millones") | `say_scaled_amount` |
| Word order of a percentage, the percent word first | `say_percent` |
| Ordinals that agree, or shorten before a noun | `say_ordinal`, given the words around the ordinal in its `Context` |
| A date, a time or an ordinal said differently after some words (a case, an article) | `say_date`, `say_time`, `say_ordinal`: `context.before` and `context.after` are the words beside it, `context.text_before` and `context.text_after` all the text on each side |
| A currency, a unit or its number said differently after some words ("od 1 zł") | `count` and `noun_form`; a `Noun` subclass can carry a form for each case |
| A plain number said differently beside some words (a day before a month's name) | `say_number`; the words themselves stay as written |
| A word written after a time that is said as part of it ("14:30 Uhr") | `time_words`, so it is replaced with the time rather than said twice |
| A reading the language isn't sure of without a cue: "5m" before "users", a number after "version", "9:30" without a word such as "at", an ordinal mark not before one of the nouns ordinals are written with | `is_sure`, given what was written, the word before and after, and any suffix; answer `False` only where a reading is likely wrong, citing the source of the cue |
| Unit abbreviations of the language's own ("seg" for seconds) | `unit_abbreviations` |
| "m", "g", "l" or "V" isn't a word of the language, so it may follow a space ("5 V") | `spaced_units` |
| Numbers often written with the other convention's separators ("3,5" where the decimal is a point, "$1,500" where it is a comma), to leave them whole | `mixes_separators` |
| A word between an amount and its currency's name in the text ("$5 millones de pesos") | `currency_linker` |
| Amounts of money grouped with spaces ("1 234,50 €"), or written with another decimal separator ("2.50 €") | `space_grouped_amounts`, `alternate_decimal` |
| Ranges of plain numbers read only before certain nouns ("2-3 días") | `is_sure`, where `context.is_range` |
| How an email domain's parts are said ("com") | `EmailWords(domains=...)` |
| Suffixes after numbers or abbreviations | `suffix_marks`, and `attach_suffix` where a suffix changes with the word it follows; it is given the `Noun` it follows, so a `Noun` subclass can carry what the suffix needs (a possessive compound, say), and an abbreviation can be given as a `Noun` for the same reason |
| A region writes or says something differently | set the attribute in `__init__`, by `region` |
| A whole category read by the language's own library | `rewrite` |

Keep each override small, and say why in a comment where the rule isn't obvious from the code. Never change a transform in `transforms/*.py` for one language: if the language needs something the base class can't express, that's a change to `SpokenLanguage` for every language, and worth raising before making it.

### Step 4: Register it

Add it next to English and Spanish in `languages/__init__.py`: import the class, call `register_language`, and add it to `__all__`. `register_language` checks every region against the categories the class claims and raises a `ValueError` naming what is missing; fix each line it names.

### Step 5: Run it on real text

Before writing cases, run the transforms on a few sentences of the kind an LLM writes in the language, through `VoiceFormatter` with every option on:

```python
VoiceFormatter(
    expand_numbers=True, normalize_times=True, expand_ordinals=True, expand_abbreviations=True
)
```

Read each output aloud as a native speaker would hear it. Fix what sounds wrong in the class, not in the cases.

### Step 6: Give it its own test file

Copy `tests/test_text_transform_language_en.py` to `tests/test_text_transform_language_<code>.py`, swap the class, and write the language's `CASES`, `(language, written, spoken)` per transform. `tests/test_text_transform_language.py` fails until the file exists.

- Cover every category the language claims, at least what the English file covers for each.
- Add a case for each override and each region that differs.
- Add cases the language must leave unchanged: a number ending a sentence before an ordinal mark, a code inside a word, an invalid date or time.
- With `SOURCE`, turn its tests and documented examples into cases, keeping its expected output where it is right.

### Step 7: Check everything

```bash
uv run pytest tests/test_text_transform_language_<code>.py tests/test_text_transform_language.py
uv run pytest tests/test_voice_formatting.py
uv run python scripts/check-test-private-access.py
uv run ruff check && uv run ruff format --check
```

`test_text_transform_language.py` also fuzzes every transform with random text in every region of the language; a failure there is a crash to fix in the class.

### Step 8: Changelog and review

Add a changelog fragment with the `changelog` skill: what the transforms now say in the language, with one example.

End with a summary for the person, and for the PR:

- What the language writes, by category, and what it leaves for the TTS service.
- Every linguistic decision made without a source, so a native speaker reviews exactly those.
- With `SOURCE`: what it reads that the language now reads, and what it reads that the language doesn't, each with an example.
- That the language needs a native speaker's review before it merges.
