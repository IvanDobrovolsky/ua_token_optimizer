import pytest
from conftest import needs_data

from ua_token_optimizer import corpora


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('"Він сказав ""так"" і пішов"', 'Він сказав "так" і пішов'),
        ('"так"', '"так"'),
        ("а\u200bб\ufeff", "аб"),
        ("  слово   і  \t слово ", "слово і слово"),
        ("и\u0306ти", "йти"),
    ],
)
def test_clean_undoes_csv_quoting_invisible_characters_and_spacing(line, expected):
    assert corpora.clean(line) == expected


def test_words_count_punctuation_marks_and_letter_runs_skip_digits_but_keep_the_apostrophe():
    assert corpora.WORDS.findall("Ціна: 1500 грн.") == ["Ціна", ":", "1500", "грн", "."]
    assert corpora.LETTER_RUNS.findall("пʼять, 5G і Wi-Fi") == ["пʼять", "G", "і", "Wi", "Fi"]  # ʼ is a letter


@needs_data
def test_the_pinned_corpora_have_their_sizes():
    assert len(corpora.bruk()) == 1444
    assert len(corpora.brown()) == 500
    assert len(corpora.brown_sentences()) == 57340
    assert [len(corpora.flores("ukr_Cyrl", s)) for s in ("devtest", "dev")] == [1012, 997]
