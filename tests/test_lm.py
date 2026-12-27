import math

import numpy as np
import pytest
import torch
from torch.nn import functional

from ua_token_optimizer.lm import config, model, train

CHECKPOINT = config.CHECKPOINTS / "uk050_v32k.pt"


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return model.LM(model.Config(vocab_size=64, n_layer=2, n_head=2, d_model=16, d_ff=32, seq_len=8))


def test_the_model_returns_next_token_logits_and_their_cross_entropy(tiny):
    x, y = torch.randint(0, 64, (3, 8)), torch.randint(0, 64, (3, 8))
    logits, loss = tiny(x, y)
    assert logits.shape == (3, 8, 64) and tiny.hidden(x).shape == (3, 8, 16)
    assert loss.item() == pytest.approx(functional.cross_entropy(logits.view(-1, 64), y.view(-1)).item())
    assert abs(loss.item() - math.log(64)) < 0.5


def test_a_position_sees_only_earlier_tokens(tiny):
    x = torch.randint(0, 64, (1, 8))
    changed = x.clone()
    changed[0, 5] = (x[0, 5] + 1) % 64
    assert torch.allclose(tiny(x)[0][0, :5], tiny(changed)[0][0, :5])
    assert not torch.allclose(tiny(x)[0][0, 5:], tiny(changed)[0][0, 5:])


def test_the_learning_rate_warms_up_then_decays_to_a_tenth():
    steps = config.TOKEN_BUDGET // train.TOKENS_PER_STEP
    warm = int(steps * config.WARMUP)
    assert train.learning_rate(0, steps) == 0
    assert train.learning_rate(warm, steps) == pytest.approx(config.LEARNING_RATE)
    assert train.learning_rate(steps, steps) == pytest.approx(0.1 * config.LEARNING_RATE)


def test_a_batch_pairs_each_window_with_the_next_tokens():
    stream = np.arange(10_000, dtype=np.uint16)
    x, y = train.batch(stream, 4, np.random.default_rng(0), "cpu")
    assert x.shape == (4, config.MODEL["seq_len"]) and torch.equal(y, x + 1)


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="the trained checkpoints are not in runs/")
def test_the_trained_checkpoints_load_into_the_model():
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    lm = model.LM(model.Config(**saved["cfg"]))
    lm.load_state_dict(saved["model"])
    assert saved["token_budget"] == config.TOKEN_BUDGET
    assert {k: saved["cfg"][k] for k in config.MODEL} == config.MODEL
