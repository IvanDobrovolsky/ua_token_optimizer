"""Every official transliteration on its own documented cases."""

import pytest
import uklatn

from ua_token_optimizer.romanization import config, transliteration

KMU_55 = [  # examples in the resolution's table
    ("Алушта", "Alushta"),
    ("Борщагівка", "Borshchahivka"),
    ("Згорани", "Zghorany"),
    ("Розгон", "Rozghon"),
    ("Юрій", "Yurii"),
    ("Знам'янка", "Znamianka"),
    ("Їжакевич", "Yizhakevych"),
    ("Яготин", "Yahotyn"),
]
CASES = [  # name, source, the system's documented rendering
    ("russian", "Щукин", "Shchukin"),
    ("russian", "Юрий", "Iurii"),
    ("russian", "Пётр", "Petr"),
    ("russian", "Подъячев", "Podieiachev"),
    ("russian", "Ярослав", "Iaroslav"),
    ("russian", "Хабаровск", "Khabarovsk"),
    ("russian", "Царицын", "Tsaritsyn"),
    ("russian", "ЮНЕСКО", "IUNESKO"),
    ("bulgarian", "България", "Bulgaria"),
    ("bulgarian", "София", "Sofia"),
    ("bulgarian", "Търговище", "Targovishte"),
    ("bulgarian", "Пазарджик", "Pazardzhik"),
    ("bulgarian", "Кюстендил", "Kyustendil"),
    ("bulgarian", "Смолян", "Smolyan"),
    ("bulgarian", "Казанлък", "Kazanlak"),
    ("bulgarian", "Враца", "Vratsa"),
    ("bulgarian", "Йордан", "Yordan"),
    ("bulgarian", "Щастие", "Shtastie"),
    ("bulgarian", "Мария е тук", "Maria e tuk"),
    ("bulgarian", "български език", "balgarski ezik"),
    ("bulgarian", "История на", "Istoria na"),
    ("macedonian", "Скопје", "Skopje"),
    ("macedonian", "Штип", "Shtip"),
    ("macedonian", "Кочани", "Kochani"),
    ("macedonian", "Ѓорче Петров", "Gjorche Petrov"),
    ("macedonian", "Кичево", "Kichevo"),
    ("macedonian", "Струмица", "Strumica"),
    ("macedonian", "Гевгелија", "Gevgelija"),
    ("macedonian", "Делчево", "Delchevo"),
    ("belarusian", "Мінск", "Minsk"),
    ("belarusian", "Гомель", "Homieĺ"),
    ("belarusian", "Магілёў", "Mahilioŭ"),
    ("belarusian", "Віцебск", "Viciebsk"),
    ("belarusian", "Гродна", "Hrodna"),
    ("belarusian", "Брэст", "Brest"),
    ("belarusian", "Беларусь", "Bielaruś"),
    ("belarusian", "Маладзечна", "Maladziečna"),
    ("belarusian", "Баранавічы", "Baranavičy"),
    ("belarusian", "Бабруйск", "Babrujsk"),
    ("belarusian", "Вялейка", "Vialiejka"),
    ("belarusian", "Ельск", "Jeĺsk"),
    ("belarusian", "Ваўкавыск", "Vaŭkavysk"),
    ("belarusian", "Жодзіна", "Žodzina"),
    ("belarusian", "Салігорск", "Salihorsk"),
    ("belarusian", "Светлагорск", "Svietlahorsk"),
    ("belarusian", "Наваполацк", "Navapolack"),
    ("belarusian", "аб'ём", "abjom"),
    ("serbian", "Љубав", "Ljubav"),
    ("serbian", "ЉУБАВ", "LJUBAV"),
    ("serbian", "Ђорђе Ћирић", "Đorđe Ćirić"),
    ("serbian", "џемпер", "džemper"),
    ("kazakh", "Қазақстан", "Qazaqstan"),
    ("kazakh", "Алматы", "Almaty"),
    ("kazakh", "Астана", "Astana"),
    ("kazakh", "Шымкент", "Şymkent"),
    ("kazakh", "Ақтөбе", "Aqtöbe"),
    ("kazakh", "Іле", "Ile"),
    ("kazakh", "Ертіс", "Ertıs"),
    ("azerbaijani", "Azərbaycan", "Азәрбајҹан"),
    ("azerbaijani", "Bakı", "Бакы"),
    ("azerbaijani", "Gəncə", "Ҝәнҹә"),
    ("azerbaijani", "Sumqayıt", "Сумгајыт"),
    ("azerbaijani", "İlham", "Илһам"),
    ("azerbaijani", "Şəki", "Шәки"),
    ("azerbaijani", "Naxçıvan", "Нахчыван"),
    ("azerbaijani", "ISTANBUL", "ЫСТАНБУЛ"),
    ("moldovan", "Republica Moldova", "Република Молдова"),
    ("moldovan", "limba moldovenească", "лимба молдовеняскэ"),
    ("moldovan", "Chișinău", "Кишинэу"),
    ("moldovan", "Ștefan cel Mare", "Штефан чел Маре"),
    ("moldovan", "George", "Ӂеорӂе"),
    ("moldovan", "cântec", "кынтек"),
    ("moldovan", "între", "ынтре"),
    ("moldovan", "și", "ши"),
    ("moldovan", "ceas", "час"),
    ("moldovan", "ciorbă", "чорбэ"),
    ("moldovan", "geam", "ӂам"),
    ("moldovan", "iarnă", "ярнэ"),
    ("moldovan", "iubire", "юбире"),
    ("moldovan", "mai", "май"),
    ("moldovan", "noi", "ной"),
    ("moldovan", "Orhei", "Орхей"),
    ("moldovan", "İzmir este", "Измир есте"),
    ("moldovan", "Soroca", "Сорока"),
    ("moldovan", "Ceadîr-Lunga", "Чадыр-Лунга"),
    ("moldovan_max", "Bălți", "Бэлць"),
    ("moldovan_max", "Căușeni", "Кэушень"),
    ("moldovan_max", "Ungheni", "Унгень"),
    ("moldovan_max", "chiar", "кяр"),
    ("moldovan_max", "piatră", "пятрэ"),
    ("moldovan_max", "lupi", "лупь"),
]


@pytest.mark.parametrize(("name", "source", "expected"), CASES)
def test_each_system_renders_its_documented_cases(name, source, expected):
    assert getattr(transliteration, name)(source) == expected


@pytest.mark.parametrize(("source", "expected"), KMU_55)
def test_kmu_55_renders_the_resolution_examples(source, expected):
    assert transliteration.SYSTEMS["KMU 55"](source) == expected


@pytest.mark.parametrize("version", ["DSTU A", "DSTU B"])
def test_dstu_9112_inverts(version):
    table = uklatn.DSTU_9112_A if version == "DSTU A" else uklatn.DSTU_9112_B
    for word in ["Борщагівка", "Згорани", "Їжакевич", "Яготин", "Щастя, ґудзик і пʼять сіл"]:
        assert uklatn.decode(transliteration.SYSTEMS[version](word), table=table) == word


def test_every_version_a_language_names_has_a_system():
    assert {v for lang in config.LANGUAGES.values() for v in lang.versions} == set(transliteration.SYSTEMS)


def test_case_follows_the_source_letter():
    assert transliteration.serbian("ЉУБАВ Љубав") == "LJUBAV Ljubav"
    assert transliteration.azerbaijani("İSTİ") == "ИСТИ"
