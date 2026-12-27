"""Official Cyrillic-Latin transliterations of nine languages by the names the results use; Ukrainian's via uklatn."""

import functools
import re
from collections.abc import Callable

import uklatn

CYRILLIC = re.compile(r"[\u0400-\u04FF]")
APOSTROPHES = set("'’ʼ")


def turkic_upper(s: str) -> str:
    """Return s in upper case with Turkic dotted and dotless i: i to İ, ı to I."""
    return "".join("İ" if c == "i" else "I" if c == "ı" else c.upper() for c in s)


def turkic_lower(c: str) -> str:
    """Return one character in lower case with Turkic dotted and dotless i."""
    return "ı" if c == "I" else "i" if c == "İ" else c.lower()


def cased(
    rendering: str, src: str, i: int, upper: Callable[[str], str], lower: Callable[[str], str] = str.lower
) -> str:
    """Return rendering with the case of the source letter src[i]: all capitals inside an upper-case word."""
    ch = src[i]
    if lower(ch) == ch or not rendering:
        return rendering
    prev = src[i - 1] if i > 0 else ""
    nxt = src[i + 1] if i + 1 < len(src) else ""
    capitals = (nxt.isalpha() and nxt.isupper()) or (
        prev.isalpha() and prev.isupper() and not (nxt.isalpha() and nxt.islower())
    )
    return upper(rendering) if capitals or len(rendering) == 1 else upper(rendering[0]) + rendering[1:]


def map_letters(
    s: str, table: dict[str, str], upper: Callable[[str], str] = str.upper, lower: Callable[[str], str] = str.lower
) -> str:
    """Return s with every letter in table replaced, keeping its case; other characters stay."""
    return "".join(cased(table[lower(ch)], s, i, upper, lower) if lower(ch) in table else ch for i, ch in enumerate(s))


def table(letters: str, renderings: str) -> dict[str, str]:
    """Return the map from each letter to its rendering; renderings are space-separated, _ for none."""
    return {k: v.replace("_", "") for k, v in zip(letters, renderings.split(), strict=True)}


SERBIAN = table("абвгдђежзијклљмнњопрстћуфхцчџш", "a b v g d đ e ž z i j k l lj m n nj o p r s t ć u f h c č dž š")
KAZAKH = table(
    "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя",
    "a ä b v g ğ d e ö j z i i k q l m n ñ o ö p r s t u ū ü f h h s ch ş ş _ y ı _ e iu ıa",
)
RUSSIAN = table(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя", "a b v g d e e zh z i i k l m n o p r s t u f kh ts ch sh shch ie y _ e iu ia"
)
BULGARIAN = table(
    "абвгдежзийклмнопрстуфхцчшщъьюяѝѐ", "a b v g d e zh z i y k l m n o p r s t u f h ts ch sh sht a y yu ya i e"
)
MACEDONIAN = table(
    "абвгдѓежзѕијклљмнњопрстќуфхцчџшѝѐ", "a b v g d gj e zh z dz i j k l lj m n nj o p r s t kj u f h c ch dj sh i e"
)
AZERBAIJANI = table(
    "abcçdeəfgğhxıijkqlmnoöprsştuüvyz", "а б ҹ ч д е ә ф ҝ ғ һ х ы и ж к г л м н о ө п р с ш т у ү в ј з"
)
BELARUSIAN = table("абвгґджзійклмнопрстуўфхцчшыэ", "a b v h g d ž z i j k l m n o p r s t u ŭ f ch c č š y e")
BELARUSIAN_IOTATED = table("еёюя", "e o u a")  # after j or i
BELARUSIAN_VOWELS = set("аеёіоуыэюя")
BELARUSIAN_SOFT = table("zlnscZLNSC", "ź ĺ ń ś ć Ź Ĺ Ń Ś Ć")  # the letter before ь
MOLDOVAN = table(
    "aăâîbdefhijklmnopqrsșştțţuvwxyzcg", "а э ы ы б д е ф х и ж к л м н о п к р с ш ш т ц ц у в в кс й з к г"
)
MOLDOVAN_VOWELS = set("aăâeiîou")


def serbian(s: str) -> str:
    """Return Serbian Cyrillic in Gaj's Latin alphabet."""
    return map_letters(s, SERBIAN)


def kazakh(s: str) -> str:
    """Return Kazakh Cyrillic in the 2021 Latin alphabet."""
    return map_letters(s, KAZAKH, upper=turkic_upper)


def russian(s: str) -> str:
    """Return Russian Cyrillic in the ICAO Doc 9303 transliteration."""
    return map_letters(s, RUSSIAN)


def macedonian(s: str) -> str:
    """Return Macedonian Cyrillic in the official ASCII romanization."""
    return map_letters(s, MACEDONIAN)


def azerbaijani(s: str) -> str:
    """Return Azerbaijani Latin in the 1958 Cyrillic alphabet."""
    return map_letters(s, AZERBAIJANI, lower=turkic_lower)


def bulgarian(s: str) -> str:
    """Return Bulgarian Cyrillic in the Streamlined System of the 2009 Transliteration Act."""
    s = re.sub(r"(?<![^\W\d_])България(?![^\W\d_])", "Bulgaria", s)  # the Act's exception; adjectives keep the rule
    s = re.sub(r"(?<![^\W\d_])БЪЛГАРИЯ(?![^\W\d_])", "BULGARIA", s)
    s = re.sub(r"([иИ])я(?![^\W\d_])", lambda m: m.group(1) + "\x00a", s)  # word-final ия is ia
    s = re.sub(r"([иИ])Я(?![^\W\d_])", lambda m: m.group(1) + "\x00A", s)
    return map_letters(s, BULGARIAN).replace("\x00", "")


def belarusian(s: str) -> str:
    """Return Belarusian Cyrillic in the 2007 national romanization."""
    out: list[str] = []
    for i, ch in enumerate(s):
        low = ch.lower()
        prev = s[i - 1] if i > 0 else ""
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if ch in APOSTROPHES and CYRILLIC.match(prev or " ") and CYRILLIC.match(nxt or " "):
            continue
        if low in BELARUSIAN_IOTATED:
            iotated = (
                not prev.isalpha() or prev in APOSTROPHES or prev.lower() in BELARUSIAN_VOWELS or prev.lower() in "йўь"
            )
            out.append(cased(("j" if iotated else "i") + BELARUSIAN_IOTATED[low], s, i, str.upper))
        elif low == "ь":
            if out and out[-1] in BELARUSIAN_SOFT and prev.lower() in "злнсц":
                out[-1] = BELARUSIAN_SOFT[out[-1]]
        else:
            out.append(cased(BELARUSIAN[low], s, i, str.upper) if low in BELARUSIAN else ch)
    return "".join(out)


def letter_at(low: str, k: int) -> str:
    """Return low[k], or an empty string outside low."""
    return low[k] if 0 <= k < len(low) else ""


def moldovan_i(low: str, i: int, longest: bool) -> tuple[str, int]:
    """Return the Cyrillic for an i at low[i] and how many letters it takes: я, ю, е, й, ь or и."""
    prev, nxt = letter_at(low, i - 1), letter_at(low, i + 1)
    after_vowel = not prev.isalpha() or prev in MOLDOVAN_VOWELS
    if nxt in ("a", "u", "e") and (after_vowel or longest):
        return {"a": "я", "u": "ю", "e": "е"}[nxt], 2
    if prev in MOLDOVAN_VOWELS and prev and nxt not in MOLDOVAN_VOWELS:  # a glide after a vowel
        return "й", 1
    if longest and prev.isalpha() and prev not in MOLDOVAN_VOWELS and not nxt.isalpha():  # final -i after a consonant
        return "ь", 1
    return "и", 1


def moldovan_unit(low: str, i: int, longest: bool) -> tuple[str, int]:
    """Return the Cyrillic for the Latin letters starting at low[i] and how many letters they take."""
    c, nxt, after = low[i], letter_at(low, i + 1), letter_at(low, i + 2)
    if c in "cg" and nxt == "h" and after in ("e", "i"):  # che, chi, ghe, ghi
        return ("к" if c == "c" else "г"), 2
    if c in "cg" and nxt in ("e", "i"):  # the e or i of cea, cio, ciu, gea, gio, giu is silent
        silent = (nxt == "e" and after == "a") or (nxt == "i" and after in ("a", "o", "u"))
        return ("ч" if c == "c" else "ӂ"), 2 if silent else 1
    if c == "e" and nxt == "a":
        return "я", 2
    if c == "i":
        return moldovan_i(low, i, longest)
    return MOLDOVAN[c], 1


def moldovan_text(s: str, longest: bool) -> str:
    """Return Romanian Latin in the 1967 Moldovan Cyrillic; longest adds the rules a dictionary would need."""
    low = "".join("i" if c == "İ" else (c.lower() if len(c.lower()) == 1 else c) for c in s)  # one letter per letter
    out, i = [], 0
    while i < len(s):
        if not low[i].isalpha() or low[i] not in MOLDOVAN:
            out.append(s[i])
            i += 1
            continue
        cyrillic, span = moldovan_unit(low, i, longest)
        out.append(cased(cyrillic, s, i, str.upper))
        i += span
    return "".join(out)


def moldovan(s: str) -> str:
    """Return Romanian Latin in Moldovan Cyrillic with only the context rules that are always right."""
    return moldovan_text(s, longest=False)


def moldovan_max(s: str) -> str:
    """Return Romanian Latin in Moldovan Cyrillic, also writing ia, iu, ie after consonants and final -i as ь."""
    return moldovan_text(s, longest=True)


SYSTEMS: dict[str, Callable[[str], str]] = {
    "KMU 55": functools.partial(uklatn.encode, table=uklatn.KMU_55),
    "DSTU A": functools.partial(uklatn.encode, table=uklatn.DSTU_9112_A),
    "DSTU B": functools.partial(uklatn.encode, table=uklatn.DSTU_9112_B),
    "ICAO 9303": russian,
    "National 2007": belarusian,
    "Streamlined 2009": bulgarian,
    "Official": macedonian,
    "Gaj Latin": serbian,
    "Latin 2021": kazakh,
    "Cyrillic 1958": azerbaijani,
    "Cyrillic 1967": moldovan,
    "Cyrillic 1967 max": moldovan_max,
}
