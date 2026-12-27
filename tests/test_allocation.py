import pytest

from ua_token_optimizer.allocation import config, corpus, train


@pytest.fixture
def pools(tmp_path, monkeypatch):
    """Point the corpora and held-out folders at a temporary multilingual Ukrainian pool of two shards."""
    monkeypatch.setattr(config, "CORPORA_DATA", tmp_path / "data")
    monkeypatch.setattr(config, "HELDOUT", tmp_path / "heldout")
    small = config.CORPORA["multilingual"].model_copy(update={"heldout_bytes": 30})
    monkeypatch.setattr(config, "CORPORA", config.CORPORA | {"multilingual": small})
    folder = tmp_path / "data" / "multilingual" / "uk"
    folder.mkdir(parents=True)
    writer = corpus.Writer(folder)
    for shard in range(2):
        writer.start()
        for doc in range(4):
            writer.write(f"документ {shard}{doc}")
    writer.file.close()
    return folder


def test_the_writer_starts_numbered_shards_of_blank_line_separated_documents(pools):
    assert [p.name for p in corpus.shards("multilingual", "uk")] == ["shard_0000.txt", "shard_0001.txt"]
    assert (pools / "shard_0000.txt").read_text().split("\n\n")[:-1] == [f"документ 0{i}" for i in range(4)]


def test_multilingual_held_out_text_is_the_tail_and_never_read_for_training(pools, tmp_path):
    held = train.held_out("multilingual", "uk").read_text()
    assert held == "документ 12\n\nдокумент 13\n\n"
    out = tmp_path / "train.txt"
    train.multilingual_text("uk", 10**6, out, skip=0)
    text = out.read_text()
    assert "документ 11" in text and "документ 12" not in text


def test_skipping_resamples_the_pool(pools, tmp_path):
    out = tmp_path / "train.txt"
    train.multilingual_text("uk", 10**6, out, skip=len("документ 00\n\n".encode()))
    assert out.read_text().startswith("документ 01")


def test_the_mix_gives_ukrainian_its_share_and_drops_a_language():
    budget, conditions = config.BUDGET["multilingual"], config.CONDITIONS["multilingual"]
    full, dropped = train.mix(conditions["ru_with_s0"]), train.mix(conditions["ru_without_s0"])
    assert full["uk"] == int(budget * 0.05) and budget - len(full) < sum(full.values()) <= budget
    assert "ru" not in dropped and dropped["uk"] == full["uk"] and dropped["bg"] > full["bg"]
    ratio = (full["de"] / full["fr"]) / (config.NATURAL_BYTES["de"] / config.NATURAL_BYTES["fr"]) ** config.ALPHA
    assert ratio == pytest.approx(1, abs=1e-6)


def test_every_language_has_a_source():
    assert corpus.source("en") == ("HuggingFaceFW/fineweb", "sample/10BT/")
    assert all(corpus.source(lang)[0] == "HuggingFaceFW/fineweb-2" for lang in config.FINEWEB2)
