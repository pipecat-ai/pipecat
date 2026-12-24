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
- `SOURCE` (optional): an existing normalizer for the language to match, a package or a repository. Its tests and documented examples become cases (Step 7), and anything it reads that the language can't yet goes in the summary.

## Scope

Handle what a voice agent says in ordinary calls: prices, dates, times, quantities, percentages. Leave everything else as written, for the TTS service to say.

- **Word lists are for grammar.** List words when they are a rule of the language that a grammar book gives in full, such as the prepositions that change a date's ending. A list of examples, such as the nouns an ordinal may stand before, is never complete: use one only as the cue `is_sure` needs to read the text at all, so that a word it misses leaves the text as written rather than said wrong.
- **A rule for a rare case needs a real sentence** that a bot said, not one made up to be hard.
- **A language's rules go in its own file.** The transforms and `languages/base.py` are shared by every language, so a rule there needs a maintainer's agreement first.

## Instructions

An agent that writes both the code and its tests repeats its mistakes in both, and the tests pass. So the readings are written before the code, by an agent that never sees it, and a person who speaks the language reviews what the transforms really say.

### Step 1: Have the expected readings written first, separately

Start a new agent for this, with none of this conversation. If you can't start one, ask the person to run this step in a new session. Give it only this:

> Write what a voice agent should say in `<language>`, in `tests/test_text_transform_language_<code>.py`. Read `tests/text_transform_language_helpers.py` for `SITUATIONS`, and `tests/test_text_transform_language_en.py` for the format. Don't read `src/pipecat/utils/text/transforms/`, git history, other branches or any other language's test file, and don't run the transforms.
>
> For each situation, write in `READINGS` one to three sentences a voice agent would say in an ordinary call, as an LLM would type them, each with what a native speaker would say aloud with every option on. Choose common sentences, not ones made to be hard, and cover each region that differs. Where the right reading can't be known from the text, the text left as written is the right answer. Where the language has no such thing, write why instead. Don't use `Gap`: say what is right, not what is easy.
>
> Write only the imports, `READINGS` and `test_reading`. Report each reading you aren't sure of, and each with another reading as good.

Then keep a copy outside the repository, for Step 8:

```bash
cp tests/test_text_transform_language_<code>.py <a temporary directory>/expected_<code>.py
```

### Step 2: Learn how the language writes and says each category

Before writing code, find out, from the language's style guides and, where given, `SOURCE`:

- How it writes numbers (separators, grouping) and says them, including whether a number agrees with its noun (gender, case) and how nouns change after a number (plural forms).
- How it writes and says amounts, percentages ("%18" or "18 %"), units, numeric dates, clock times and ordinals ("3rd", "3.º", "3.").
- How it says a day beside a month's name ("3 maja", "May 3"), alone and after the prepositions common with dates.
- Whether suffixes are written after numbers or abbreviations ("EU:n", "5:ssä").
- Which regions differ, and how.
- Whether a library already says numbers in the language well. `num2words` is the default (`cardinal`, `say_ordinal`); check its output, since a supported language may still need an override (num2words may join a language's number words into one).

### Step 3: Write the class, checking its data against CLDR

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
- **A currency or a unit with no member:** when a region's own currency, or a unit people there use daily, isn't in `Currency` or `Unit`, add the member in `languages/base.py`, name it in this language only, and say so in the summary. This is the one change to shared code a language may need.
- **Number forms:** where a number or an ordinal changes with gender or case, Unicode's spelling rules have many of the forms, so they needn't be written from memory: `RbnfEngine.for_language("de")` from `unicode_rbnf` (`uv run --with unicode-rbnf`) lists them in `rulesets`, and `format_number(3, ruleset_names=["spellout-ordinal-n"]).text` is "dritten". Some languages have no ordinals there.
- **Regions:** run the separator and currency lookups for each regional `Language` value (`Locale.parse("es_MX")`, with `numbers.get_territory_currencies("MX")` for its currency). Every region whose answers differ from the language's needs its own handling in `__init__`.

CLDR's names are written forms, not always what is said: correct them for speech (CLDR may write a rate with a slash, "km/h"), and add subunits and genders, which CLDR doesn't give. CLDR has none of the words a transform reads between numbers (`point`, `minus`, `to`, `percent`, `per`, `cents_joiner`, `email_words`) or the `ordinal_marks`; take those from the language's own sources. Implement `say_date` and `say_time`, and set `categories` to what the language writes, leaving a category out rather than claiming it half done.

### Step 4: Write the grammar as overrides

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
| A whole category read by the language's own library | `rewrite`. Not for grammar: if nothing above fits, say so in the summary |

Keep each override small, and say why in a comment where the rule isn't obvious from the code. Never change a transform in `transforms/*.py` for one language: if the language needs something the base class can't express, that's a change to `SpokenLanguage` for every language, and worth raising before making it.

### Step 5: Register it

Add it next to English and Spanish in `languages/__init__.py`: import the class, call `register_language`, and add it to `__all__`. `register_language` checks every region against the categories the class claims and raises a `ValueError` naming what is missing; fix each line it names.

### Step 6: Make the readings pass

Run the readings from Step 1 and fix the class, not the readings:

```bash
uv run pytest tests/test_text_transform_language_<code>.py
```

A reading may change only when the new one is as good to a native speaker, or the first was wrong. When the language can't say a reading yet, make it a `Gap` with what should be said and why it can't be: what in the transforms or `SpokenLanguage` is missing, not that the class doesn't do it yet. A gap that leaves the text as written is better than one that says it wrong, so where a reading is wrong, first try to have `is_sure` leave it. Both are listed for the reviewer in Step 8, so neither is a way to make a test pass.

Then start another new agent, again without this conversation or the code. Have it write 15 more sentences a voice agent would say in ordinary calls in the language, unlike those in the test file, each with what it should sound like, as `READINGS` in `<a temporary directory>/more_<code>.py`, under the situation each is closest to. Keep that file as it is written. Run its sentences through the transforms with every option on, and by default, and compare. Add every sentence to `READINGS` in the test file, right or wrong. Fix one that is common and said wrong; for one that is rare, have `is_sure` leave it as written, or make it a `Gap`.

Fix the pattern, not the sentence: when one is wrong, try the same thing with a few common words of its kind before going on.

### Step 7: Finish its test file, and check everything

Add to the test file, as `tests/test_text_transform_language_en.py` has them:

- `EVERYDAY`: sentences a bot commonly says, by default and with every option on.
- `CASES`: for every category the language claims, at least what the English file covers, a case for each override, and each region that differs. Include text the language must leave unchanged: a code inside a word, an invalid date or time.
- With `SOURCE`, its tests and documented examples, keeping its expected output where it is right.

```bash
uv run pytest tests/test_text_transform_language_<code>.py tests/test_text_transform_language.py
uv run pytest tests/test_voice_formatting.py
uv run python scripts/check-test-private-access.py
uv run ruff check && uv run ruff format --check
uv run pyright src/pipecat/utils/text/transforms tests/test_text_transform_language_<code>.py
```

`test_text_transform_language.py` checks every language: a reading for each situation, numbers read whole or left alone in every region, the same reading whatever punctuation is around a sentence, and random text. Fix a failure in the class. A shared test or helper needs no change for a new language; if one seems to, say so in the summary.

### Step 8: Stop for a native speaker's review

Make the review sheet, which shows what the transforms say now rather than what the tests expect:

```bash
uv run python scripts/show-language-readings.py <code> --expected <a temporary directory>/expected_<code>.py <a temporary directory>/more_<code>.py
```

Give it to the person with every linguistic decision made without a source, and tell them what is known to be said wrong. The tables before the appendix are what they need to read. Ask them to read it aloud and correct it, and which regions they can speak for. If they don't speak the language, say that someone who does must review it before it merges.

**Stop here until they answer.** Put each correction in `READINGS` first, then fix the class, and run Step 7 again.

### Step 9: Changelog and pull request

Add a changelog fragment with the `changelog` skill: what the transforms now say in the language, with one example.

End with a summary for the PR:

- What the language writes, by category, and what it leaves for the TTS service.
- Who reviewed the readings, for which regions, and what they corrected. If no native speaker has, say so.
- The known gaps, and each decision made without a source.
- Any `rewrite` of a category, and what the transforms would need so it isn't necessary.
- With `SOURCE`: what it reads that the language now reads, and what it reads that the language doesn't, each with an example.
