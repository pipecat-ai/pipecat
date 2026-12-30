#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Turkish, for the transforms that write words.

Turkish writes a decimal comma and groups thousands with a period ("1.250,75"),
puts the percent sign first ("%18", "yüzde on sekiz"), writes an ordinal as a
number and a period ("3. taksit"), and joins case and other suffixes to a number or
an abbreviation with an apostrophe ("5'te", "25 TL'den"). A noun stays singular
after a number ("beş kilometre").
"""

import re
from dataclasses import dataclass
from datetime import datetime

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    Context,
    Currency,
    CurrencyName,
    EmailWords,
    Gender,
    Noun,
    SpokenLanguage,
    TemperatureScale,
    TransformCategory,
    Unit,
)

# Numbers

_ONES = ("", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
_TENS = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
_SCALES = ("", "bin", "milyon", "milyar", "trilyon", "katrilyon")


def _below_thousand(n: int) -> list[str]:
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    # "yüz", not "bir yüz".
    words = ([_ONES[hundreds]] if hundreds > 1 else []) + (["yüz"] if hundreds else [])
    return words + [w for w in (_TENS[tens], _ONES[ones]) if w]


def _lower(text: str) -> str:
    """Lowercase Turkish text, whose "I" and "İ" are the capitals of "ı" and "i"."""
    return text.replace("I", "ı").replace("İ", "i").lower()


# Vowel harmony

_VOWELS = "aeıioöuü"
_FRONT = "eiöü"
# The high vowel each vowel's harmony takes: "ı" after "a", "ü" after "ö".
_HIGH = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}
_VOICELESS = "fstkçşhp"

# Loanwords whose suffixes take front vowels after a back vowel ("saatte").
_FRONT_STEMS = ("saat",)


def _last_vowel(word: str) -> str:
    if word.endswith(_FRONT_STEMS):
        return "e"
    return next((c for c in reversed(_lower(word)) if c in _VOWELS), "e")


def _harmonize(stem: str, suffix: str) -> str:
    """Write a suffix the way it follows *stem*: its vowels and a leading d or t."""
    # "-ki" after the locative or genitive never changes, and what follows it is in
    # harmony with it ("2026'dakiler"). Nor does "-ken" ("lirasıyken").
    if invariant := re.fullmatch(r"(.*?(?:[dt][ae]|[ıiuü]n))ki(.*)", suffix):
        before, after = invariant.groups()
        return _harmonize(stem, before) + "ki" + _harmonize("ki", after)
    if suffix.endswith("ken"):
        return _harmonize(stem, suffix[:-3]) + "ken"
    vowel, out = _last_vowel(stem), []
    for i, c in enumerate(suffix):
        if c in "ea":
            c = "e" if vowel in _FRONT else "a"
        elif c in "ıiuü":
            c = _HIGH[vowel]
        elif i == 0 and c in "dt":
            c = "t" if stem[-1] in _VOICELESS else "d"
        if c in _VOWELS:
            vowel = c
        out.append(c)
    return "".join(out)


def _soften(stem: str, suffix: str) -> str:
    """Voice the final t of "dört" before a vowel ("dörde", "dördü")."""
    if stem.endswith("dört") and suffix[:1] in _VOWELS:
        return stem[:-1] + "d"
    return stem


# The kinds of suffix that follow a noun differently, as written.
_POSSESSOR = re.compile(r"[ıiuü]?m|n|[ıiuü]?[mn][ıiuü]z.*")  # "'m", "'niz": my, your
_POSSESSIVE = re.compile(r"s([ıiuü])(?!z)(.*)")  # "'si", "'sinden": its
_CASE = re.compile(r"[aeıiuü].*|[dt][ae].*")  # "'e", "'in", "'den"
_GENITIVE = re.compile(r"[ıiuü]n(ki.*)?")
_INSTRUMENTAL = ("la", "le")


def _join(stem: str, suffix: str) -> str:
    """Join a suffix to the word it follows, in harmony with it."""
    return _soften(stem, suffix) + _harmonize(stem, suffix)


@dataclass(frozen=True)
class _Noun(Noun):
    """A Turkish noun, and its head if it is a possessive compound ("Türk lirası").

    Parameters:
        head: The compound without its possessive ("Türk lira"), or ``None`` for any
            other noun. The compound takes "n" before a case suffix ("Türk
            lirasından"), and its head takes "-lik", "-siz" and a possessor ("Türk
            liralık", "Türk liram").
    """

    head: str | None = None


def _noun(name: str, head: str | None = None) -> _Noun:
    # A Turkish noun keeps one form after any number.
    return _Noun(name, name, head=head)


# The words that make a reading sure.
_TIME_CUES = frozenset({"saat", "saati", "saatte"})
_AFTER_TIME = frozenset({"saatinde", "saatlerinde"})
# "'yı" follows a verse or a score as well as a time ("Yuhanna 3:16'yı oku").
_ACCUSATIVE = frozenset({"ı", "i", "u", "ü", "yı", "yi", "yu", "yü"})
_DATE_CUES = frozenset({"tarih", "tarihi", "tarihinde", "tarihine"})
# The nouns an ordinal is written before ("3. taksit"), with the case endings they
# carry there ("katında", "sırada").
_ORDINAL_NOUNS = (
    "kat", "taksit", "kez", "sıra", "seans", "ders", "madde", "sınıf", "sayfa",
    "bölüm", "kademe", "yüzyıl", "sokak", "sokağ", "cadde", "gün", "hafta", "ay",
)  # fmt: skip
_ORDINAL_NOUN_ENDINGS = frozenset(
    {
        "", "ı", "i", "u", "ü", "a", "e", "ya", "ye", "da", "de", "ta", "te", "dan", "den",
        "tan", "ten", "ın", "in", "un", "ün", "nın", "nin", "ında", "inde", "unda", "ünde",
        "ına", "ine", "una", "üne", "sı", "si", "sında", "sinde", "sına", "sine", "sının",
        "sinin", "ki", "daki", "deki", "taki", "teki", "ları", "leri",
        "lık", "lik", "luk", "lük",
    }
)  # fmt: skip
# The nouns a range of plain numbers is written before ("2-3 gün", "10-15 kişi").
_RANGE_NOUNS = ("gün", "kişi", "adet", "yaş")
# How the word after an amount starts when it names the currency again ("₺500 liraya").
_CURRENCY_WORDS = ("lira", "dolar", "avro", "euro", "sterlin")
# The word after a range that makes it "ile" rather than "ila" ("on üç ile on yedi
# arası").
_BETWEEN = frozenset({"arası", "arasında", "arasındaki", "aralığı", "aralığında"})


def _is_noun(word: str | None, nouns: tuple[str, ...]) -> bool:
    """Whether *word* is one of *nouns*, with or without a case ending ("katında")."""
    word = _lower(word or "")
    return any(
        word.startswith(noun) and word[len(noun) :] in _ORDINAL_NOUN_ENDINGS for noun in nouns
    )


class Turkish(SpokenLanguage):
    """Turkish, which writes every category."""

    language = Language.TR
    categories = frozenset(TransformCategory)

    decimal = ","
    group = "."
    # A bot may write "1,500 TL" or "$1,500" for a thousand and five hundred.
    mixes_separators = True
    point = "virgül"
    minus = "eksi"
    to = "ila"

    percent = "yüzde"
    percent_before = True

    currency_codes = {
        "TL": Currency.LIRA,
        "TRY": Currency.LIRA,
        "USD": Currency.DOLLAR,
        "EUR": Currency.EURO,
        "GBP": Currency.POUND,
    }
    currency_names = {
        Currency.LIRA: CurrencyName(_noun("Türk lirası", head="Türk lira"), _noun("kuruş")),
        Currency.DOLLAR: CurrencyName(_noun("dolar"), _noun("sent")),
        Currency.EURO: CurrencyName(_noun("avro"), _noun("sent")),
        Currency.POUND: CurrencyName(_noun("sterlin"), _noun("peni")),
    }
    scale_words = {"bin": "bin", "milyon": "milyon", "milyar": "milyar", "trilyon": "trilyon"}
    # Amounts and their subunits are said one after the other:
    # "yirmi beş Türk lirası elli kuruş".
    cents_joiner = ""
    symbol_after = True
    # Amounts are also grouped with spaces ("1 234,50 TL"), and a dot that can't
    # group thousands is the decimal ("2.50 TL").
    space_grouped_amounts = True
    alternate_decimal = "."

    unit_names = {
        Unit.KILOMETER: _noun("kilometre"),
        Unit.METER: _noun("metre"),
        Unit.CENTIMETER: _noun("santimetre"),
        Unit.MILLIMETER: _noun("milimetre"),
        Unit.KILOGRAM: _noun("kilogram"),
        Unit.GRAM: _noun("gram"),
        Unit.MILLIGRAM: _noun("miligram"),
        Unit.LITER: _noun("litre"),
        Unit.MILLILITER: _noun("mililitre"),
        Unit.KILOMETERS_PER_HOUR: _noun("kilometre saat"),
        Unit.KILOBYTE: _noun("kilobayt"),
        Unit.MEGABYTE: _noun("megabayt"),
        Unit.GIGABYTE: _noun("gigabayt"),
        Unit.TERABYTE: _noun("terabayt"),
        Unit.KILOBITS_PER_SECOND: _noun("kilobit saniye"),
        Unit.MEGABITS_PER_SECOND: _noun("megabit saniye"),
        Unit.GIGABITS_PER_SECOND: _noun("gigabit saniye"),
        Unit.TERABITS_PER_SECOND: _noun("terabit saniye"),
        Unit.HERTZ: _noun("hertz"),
        Unit.KILOHERTZ: _noun("kilohertz"),
        Unit.MEGAHERTZ: _noun("megahertz"),
        Unit.GIGAHERTZ: _noun("gigahertz"),
        Unit.HOUR: _noun("saat"),
        Unit.MINUTE: _noun("dakika"),
        Unit.SECOND: _noun("saniye"),
        Unit.MILLISECOND: _noun("milisaniye"),
        Unit.DEGREE: _noun("derece"),
        Unit.VOLT: _noun("volt"),
        Unit.KILOWATT: _noun("kilovat"),
        Unit.KILOWATT_HOUR: _noun("kilovat saat"),
        Unit.SQUARE_CENTIMETER: _noun("santimetrekare"),
        Unit.SQUARE_METER: _noun("metrekare"),
        Unit.SQUARE_KILOMETER: _noun("kilometrekare"),
        Unit.CUBIC_METER: _noun("metreküp"),
    }
    # A rate is read in its written order, with no word between: "beş metre saniye".
    unit_abbreviations = {
        "dk": Unit.MINUTE,
        "sn": Unit.SECOND,
        "sa": Unit.HOUR,
        "lt": Unit.LITER,
        "gr": Unit.GRAM,
    }
    # None of these letters is a Turkish word, so each may follow a space ("5 V").
    spaced_units = frozenset({Unit.METER, Unit.GRAM, Unit.LITER, Unit.VOLT})
    per = ""
    temperature_scales = {
        TemperatureScale.CELSIUS: "Santigrat",
        TemperatureScale.FAHRENHEIT: "Fahrenhayt",
    }

    email_words = EmailWords(
        at="et",
        dot="nokta",
        underscore="alt çizgi",
        dash="tire",
        plus="artı",
        domains={"com": "kom", "tr": "te re"},
    )

    day_first = True
    date_separators = "./"
    # Clocks are written "14:30" or "14.30".
    time_separators = ":."

    ordinal_marks = {".": None}
    roman_ordinals = True

    # Titles and prose abbreviations are said in full, initialisms by their
    # Turkish letter names.
    abbreviations = {
        "TL": _noun("Türk lirası", head="Türk lira"),
        "KDV": _noun("katma değer vergisi", head="katma değer vergi"),
        "Dr.": "doktor",
        "Prof.": "profesör",
        "Doç.": "doçent",
        "vb.": "ve benzeri",
        "IBAN": "iban",
        "NATO": "nato",
        "TBMM": "te be me me",
        "PTT": "pe te te",
        "ABD": "a be de",
        "AB": "a be",
        "BM": "be me",
        "TC": "te ce",
    }

    suffix_marks = frozenset({"'", "’"})

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("bin iki yüz elli").

        num2words joins Turkish number words ("binikiyüzelli"), so they are spelled here.
        """
        if n == 0:
            return "sıfır"
        if n >= 1000 ** len(_SCALES):
            return " ".join(_ONES[int(d)] or "sıfır" for d in str(n))
        groups: list[list[str]] = []
        for scale in _SCALES:
            n, group = divmod(n, 1000)
            if group:
                # "bin", not "bir bin"; but "bir milyon".
                words = [] if scale == "bin" and group == 1 else _below_thousand(group)
                groups.insert(0, words + ([scale] if scale else []))
            if not n:
                break
        return " ".join(w for group in groups for w in group)

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str:
        """Spell a number before its unit ("beş kilometre", "iki virgül beş kilometre")."""
        return self.spell_decimal(whole, fraction)

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Spell a range's first number ("on ila on beş kilometre")."""
        return self.cardinal(n)

    def range_word(self, following: str | None) -> str:
        """Read a range's dash "ila", or "ile" before "arası" and its forms."""
        return "ile" if _lower(following or "") in _BETWEEN else "ila"

    def say_percent_range(self, low: str, high: str, word: str) -> str:
        """Say a range of percentages, its word once and first ("yüzde beş ila on")."""
        return f"{self.percent} {low} {word} {high}"

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether Turkish is sure enough to say what was found.

        A time ("14:30", "14.30") needs "saat" before it, a suffix other than the
        accusative ("14.30'da", not "3:16'yı") or "saatinde" after it, or to be in a
        range written with colons, and a day-first date a "tarih" cue before or after it
        or a suffix, an ordinal ("3.") one of the nouns ordinals are written before ("3.
        taksit"; capitalized, only where the ordinal starts the sentence, since "3." may
        also end one), and a range of plain numbers one of the nouns such ranges count
        ("2-3 gün"). An amount whose currency is named again in other words ("₺500
        liraya") is left as written, and so is the "1" of "1 bin", which is said "bin".
        """
        before = _lower(context.before or "")
        if category is TransformCategory.TIMES:
            has_suffix = context.suffix is not None and _lower(context.suffix) not in _ACCUSATIVE
            after = _lower(context.after or "")
            # With dots, a range may be of prices ("3.45-4.20 arası").
            is_range = "." not in context.written and (context.is_range or after in _BETWEEN)
            return has_suffix or is_range or before in _TIME_CUES or after in _AFTER_TIME
        if category is TransformCategory.CURRENCY:
            return not _lower(context.after or "").startswith(_CURRENCY_WORDS)
        if category is TransformCategory.DATES and not context.written[:4].isdigit():
            after = _lower(context.after or "")
            return context.suffix is not None or before in _DATE_CUES or after in _DATE_CUES
        if category is TransformCategory.ORDINALS and context.written.endswith("."):
            starts_sentence = context.before is None
            return _is_noun(context.after, _ORDINAL_NOUNS) and (
                starts_sentence or (context.after or "")[:1].islower()
            )
        if category is TransformCategory.NUMBERS:
            if context.is_range:
                return _is_noun(context.after, _RANGE_NOUNS)
            if context.written == "1" and _lower(context.after or "") == "bin":
                return False
        return super().is_sure(category, context)

    def say_percent(self, whole: int, fraction: str) -> str:
        """Say a percentage, its word first ("yüzde on iki virgül beş")."""
        return f"{self.percent} {self.spell_decimal(whole, fraction)}"

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount written with scale words ("iki virgül beş milyon Türk lirası")."""
        if whole == 1 and not fraction and scale[0] == "bin":
            # "bin Türk lirası", not "bir bin".
            return self.with_noun(" ".join(scale), currency.unit.other)
        return super().say_scaled_amount(whole, fraction, scale, currency)

    def say_date(self, date: datetime) -> str:
        """Say a date ("beş Mart iki bin yirmi altı")."""
        return (
            f"{self.cardinal(date.day)} {_MONTH_NAMES[date.month - 1]} {self.cardinal(date.year)}"
        )

    def say_time(self, hour: int, minute: int) -> str:
        """Say a clock time ("on dört otuz", "dokuz sıfır beş", "on dört")."""
        if minute == 0:
            return self.cardinal(hour)
        # Two-digit minutes keep the written zero: "09:05" is "dokuz sıfır beş".
        zero = "sıfır " if minute < 10 else ""
        return f"{self.cardinal(hour)} {zero}{self.cardinal(minute)}"

    def say_ordinal(self, n: int, gender: Gender | None, before_noun: bool) -> str:
        """Say an ordinal ("üçüncü", "yirmi birinci")."""
        words = self.cardinal(n)
        high = _HIGH[_last_vowel(words)]
        # "-ncı" after a vowel, "-ıncı" after a consonant, in harmony with the number.
        suffix = f"nc{high}" if words[-1] in _VOWELS else f"{high}nc{high}"
        return _soften(words, suffix) + suffix

    def attach_suffix(self, words: str, suffix: str, noun: Noun | None) -> str:
        """Join a suffix to what was said, in harmony with the spoken word.

        A suffix is written for the written form ("TL'ye", for "te le"), and is said for
        the spoken one: the letter that links it to a vowel ("y", "n" or "s") is chosen
        again ("Türk lirasına", "elli kuruşa"). A possessive compound takes "n" before a
        case suffix, already has the possessive "-si", and gives its head to "-lik",
        "-siz" and a possessor ("Türk liralık", "Türk liranız").
        """
        suffix = _lower(suffix)
        if words[-1].isdigit():
            # Digits left for the TTS service ("2 0 2 6") keep their suffix as written.
            return f"{words}'{suffix}"
        head = None
        if isinstance(noun, _Noun) and noun.head:
            # What was said, ending in the noun's head: "yirmi beş Türk lira".
            head = words.removesuffix(noun.one) + noun.head

        if _POSSESSOR.fullmatch(suffix):
            stem = head or words
            core = suffix.lstrip("ıiuü")
            return _join(stem, core if stem[-1] in _VOWELS else f"ı{core}")

        if possessive := _POSSESSIVE.fullmatch(suffix):
            vowel, rest = possessive.groups()
            if head:
                return _join(words, rest)
            link = "s" if words[-1] in _VOWELS else ""
            return _join(words, f"{link}{vowel}{rest}")

        if head and suffix[0] in "ls" and suffix not in _INSTRUMENTAL:
            return _join(head, suffix)

        # The suffix without the letter that linked it to the written form.
        linked = suffix[0] == "y" or (suffix[0] == "n" and suffix[1] in _VOWELS)
        core = suffix[1:] if linked and len(suffix) > 1 else suffix
        if head and _CASE.fullmatch(core):
            return _join(f"{words}n", core)
        link = ""
        if words[-1] in _VOWELS:
            if _GENITIVE.fullmatch(core):
                link = "n"
            elif core[0] in _VOWELS or suffix[0] == "y" or core in _INSTRUMENTAL:
                link = "y"
        return _join(words, link + core)


_MONTH_NAMES = (
    "Ocak",
    "Şubat",
    "Mart",
    "Nisan",
    "Mayıs",
    "Haziran",
    "Temmuz",
    "Ağustos",
    "Eylül",
    "Ekim",
    "Kasım",
    "Aralık",
)
