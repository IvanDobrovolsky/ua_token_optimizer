import pytest

from ua_token_optimizer.compression import knowledge_base, methods

CONTEXT = (
    "Товар: Ноутбук Lenovo IdeaPad 5\nЦіна: 25999 грн\nБренд: Lenovo\nНаявність: В наявності\n"
    "Опис: легкий і тонкий ноутбук для роботи та навчання"
)


def product(**fields):
    return {
        "id": 1,
        "category": "laptops",
        "title": "Ноутбук Lenovo IdeaPad 5 14 дюймів, сріблястий, 16 ГБ пам'яті",
        "price": 25999,
        "brand": "Lenovo",
        "sell_status": "available",
    } | fields


def test_truncation_keeps_the_first_half_of_the_tokens():
    short = methods.truncate(CONTEXT)
    assert CONTEXT.startswith(short)
    assert methods.tokens(short) == methods.tokens(CONTEXT) // 2


def test_random_tokens_depend_only_on_the_seed():
    assert methods.random_tokens(CONTEXT, 1) == methods.random_tokens(CONTEXT, 1)
    assert methods.random_tokens(CONTEXT, 1) != methods.random_tokens(CONTEXT, 2)


def test_stopword_removal_drops_function_words_and_keeps_numbers():
    out = methods.stopwords(CONTEXT)
    assert "25999" in out and " і " not in out and " для " not in out
    assert "Lenovo" in out


def test_field_lines_keep_the_fields_and_drop_free_text():
    assert methods.field_lines(CONTEXT).split("\n") == CONTEXT.split("\n")[:4]


@pytest.mark.parametrize(
    ("query", "kept"),
    [
        ({"type": "price", "expected": {"price": 25999}}, True),
        ({"type": "cheapest", "expected": {"price": 1999}}, False),
        ({"type": "top3", "expected": [{"price": 25999}, {"price": 1999}]}, False),
        ({"type": "budget", "expected": [{"price": 25999}, {"price": 1999}]}, True),
        ({"type": "compare", "expected": {"p1_rating": 4.5, "p2_rating": 4.8}}, False),
        ({"type": "brand", "expected": {"brand": "LENOVO"}}, True),
    ],
)
def test_retained_looks_for_each_query_types_answer(query, kept):
    assert methods.retained(query, CONTEXT) is kept


def test_a_document_lists_the_fields_with_the_spec_header_whenever_there_are_specs():
    doc = knowledge_base.document(product(old_price=29999, specs=[{"name": "Колір", "value": ""}]))
    assert doc.split("\n") == [
        "Товар: Ноутбук Lenovo IdeaPad 5 14 дюймів, сріблястий, 16 ГБ пам'яті",
        "Ціна: 25999 грн",
        "Стара ціна: 29999 грн (знижка 13%)",
        "Бренд: Lenovo",
        "Наявність: В наявності",
        "Характеристики:",
    ]


def test_distinct_keeps_the_fullest_record_of_each_product_in_the_categories():
    sparse, full, other = product(), product(seller_name="Rozetka"), product(id=2, category="books")
    assert knowledge_base.distinct([sparse, full, other]) == [full]


def test_two_products_with_one_document_stop_the_build():
    with pytest.raises(ValueError, match="same document"):
        knowledge_base.knowledge_base([product(), product(id=2)])
