"""
Individual optimization techniques for Ukrainian text tokenization.
Each technique can be benchmarked independently.
"""

import re
from collections import Counter

import pymorphy3

morph = pymorphy3.MorphAnalyzer(lang="uk")

CYRILLIC_WORD_RE = re.compile(r"[а-яіїєґ']+", re.IGNORECASE)

# Numerals: spelled-out → digit
NUMERAL_MAP = {
    "нуль": "0", "один": "1", "одна": "1", "одне": "1",
    "два": "2", "дві": "2", "три": "3", "чотири": "4",
    "п'ять": "5", "шість": "6", "сім": "7", "вісім": "8", "дев'ять": "9",
    "десять": "10", "одинадцять": "11", "дванадцять": "12",
    "тринадцять": "13", "чотирнадцять": "14", "п'ятнадцять": "15",
    "шістнадцять": "16", "сімнадцять": "17", "вісімнадцять": "18",
    "дев'ятнадцять": "19", "двадцять": "20", "тридцять": "30",
    "сорок": "40", "п'ятдесят": "50", "шістдесят": "60",
    "сімдесят": "70", "вісімдесят": "80", "дев'яносто": "90",
    "сто": "100", "двісті": "200", "триста": "300",
    "чотириста": "400", "п'ятсот": "500", "шістсот": "600",
    "сімсот": "700", "вісімсот": "800", "дев'ятсот": "900",
    "тисяча": "1000", "тисячі": "1000", "тисяч": "1000",
    "мільйон": "1000000", "мільйони": "1000000", "мільйонів": "1000000",
    "мільярд": "1000000000",
}

# Common Ukrainian abbreviations and their expansions
ABBREVIATIONS = {
    # Contract: long form → short (saves tokens if short is 1 token)
    "укрзалізниця": "УЗ",
    "приватбанк": "ПБ",
    "верховна рада": "ВР",
    "кабінет міністрів": "КМУ",
    "міністерство внутрішніх справ": "МВС",
    "міністерство освіти і науки": "МОН",
    "фізична особа-підприємець": "ФОП",
    "єдиний соціальний внесок": "ЄСВ",
    "податок на додану вартість": "ПДВ",
    "ідентифікаційний номер": "ІПН",
}

# Common compound words and potential splits
COMPOUNDS = {
    "держслужбовець": "державний службовець",
    "держпослуги": "державні послуги",
    "держреєстрація": "державна реєстрація",
    "сільгосп": "сільське господарство",
    "райдержадміністрація": "районна державна адміністрація",
    "облдержадміністрація": "обласна державна адміністрація",
    "загальнообов'язковий": "загально обов'язковий",
    "зовнішньоекономічний": "зовнішньо економічний",
    "внутрішньодержавний": "внутрішньо державний",
    "загальнодержавний": "загально державний",
    "природоохоронний": "природо охоронний",
    "правоохоронний": "право охоронний",
}


def apply_numeral_optimization(text: str) -> str:
    """Replace spelled-out Ukrainian numerals with digits."""
    result = text
    for word, digit in sorted(NUMERAL_MAP.items(), key=lambda x: -len(x[0])):
        result = re.sub(r"\b" + re.escape(word) + r"\b", digit, result, flags=re.IGNORECASE)
    return result


def apply_abbreviation_contraction(text: str) -> str:
    """Contract common long-form Ukrainian phrases to abbreviations."""
    result = text
    for long_form, short in sorted(ABBREVIATIONS.items(), key=lambda x: -len(x[0])):
        result = re.sub(re.escape(long_form), short, result, flags=re.IGNORECASE)
    return result


def apply_compound_splitting(text: str) -> str:
    """Split compound words into components."""
    result = text
    for compound, split in sorted(COMPOUNDS.items(), key=lambda x: -len(x[0])):
        result = re.sub(r"\b" + re.escape(compound) + r"\b", split, result, flags=re.IGNORECASE)
    return result


def find_cheapest_form(word: str, count_fn) -> tuple[str, int, int]:
    """Find the morphological form that tokenizes into fewest tokens.

    Returns (cheapest_form, original_tokens, cheapest_tokens).
    """
    parsed = morph.parse(word)
    if not parsed:
        orig_count = count_fn(word)
        return word, orig_count, orig_count

    orig_count = count_fn(word)

    # Get all forms of this word
    best_form = word
    best_count = orig_count

    try:
        lexeme = parsed[0].lexeme
    except Exception:
        return word, orig_count, orig_count

    for form_obj in lexeme:
        form = form_obj.word
        form_count = count_fn(form)
        if form_count < best_count:
            best_count = form_count
            best_form = form

    return best_form, orig_count, best_count


def analyze_morphological_savings(text: str, count_fn, min_freq: int = 5) -> dict:
    """Analyze potential savings from morphological normalization.

    NOTE: This measures the CEILING — actual savings would be lower because
    you can't always substitute a different grammatical case without
    changing the sentence meaning.
    """
    words = re.findall(r"[а-яіїєґ']{4,}", text.lower())
    freq = Counter(words)

    total_original = 0
    total_cheapest = 0
    candidates = []

    analyzed = 0
    for word, count in sorted(freq.items(), key=lambda x: -x[1]):
        if count < min_freq:
            continue
        if analyzed >= 5000:  # Cap for speed
            break
        analyzed += 1

        cheapest, orig_tokens, cheap_tokens = find_cheapest_form(word, count_fn)
        saving = orig_tokens - cheap_tokens

        total_original += orig_tokens * count
        total_cheapest += cheap_tokens * count

        if saving > 0:
            candidates.append({
                "word": word,
                "cheapest_form": cheapest,
                "freq": count,
                "orig_tokens": orig_tokens,
                "cheapest_tokens": cheap_tokens,
                "saving_per_word": saving,
                "total_saving": saving * count,
            })

    candidates.sort(key=lambda x: -x["total_saving"])

    return {
        "total_original": total_original,
        "total_cheapest": total_cheapest,
        "total_saving": total_original - total_cheapest,
        "reduction_pct": (total_original - total_cheapest) / total_original * 100 if total_original else 0,
        "candidates": candidates,
    }
