"""Train each condition's language model on its token stream at the shared token budget; an argument picks one."""

import json
import logging
import math
import sys
import time

import numpy as np
import torch

import ua_token_optimizer.log
from ua_token_optimizer.lm import config, model

logger = logging.getLogger(__name__)
TOKENS_PER_STEP = config.BATCH * config.MODEL["seq_len"] * config.ACCUMULATE


def batch(stream: np.ndarray, size: int, rng: np.random.Generator, on: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return size random windows of the stream and the same windows shifted by one token."""
    seq = config.MODEL["seq_len"]
    starts = rng.integers(0, len(stream) - seq - 1, size=size)
    x = np.stack([stream[i : i + seq] for i in starts]).astype(np.int64)
    y = np.stack([stream[i + 1 : i + 1 + seq] for i in starts]).astype(np.int64)
    return torch.from_numpy(x).to(on), torch.from_numpy(y).to(on)


@torch.no_grad()
def validation_loss(lm: model.LM, stream: np.ndarray, on: str, batches: int = 40) -> float:
    """Return the mean loss over 40 fixed random batches of 8 windows."""
    lm.eval()
    rng = np.random.default_rng(0)
    loss = sum(lm(*batch(stream, 8, rng, on))[1].item() for _ in range(batches)) / batches
    lm.train()
    return loss


def learning_rate(step: int, steps: int) -> float:
    """Return the learning rate: linear warm-up, then cosine decay to a tenth."""
    warm = max(10, int(steps * config.WARMUP))
    if step < warm:
        return config.LEARNING_RATE * step / warm
    progress = (step - warm) / max(1, steps - warm)
    return 0.1 * config.LEARNING_RATE + 0.9 * config.LEARNING_RATE * 0.5 * (1 + math.cos(math.pi * progress))


def save(lm: model.LM, name: str, step: int, budget: int, final: bool) -> None:
    """Save the model's weights and shape with its steps and token budget, as the final or the interim checkpoint."""
    path = config.CHECKPOINTS / (f"{name}.pt" if final else f"{name}.interim.pt")
    torch.save(
        {"model": lm.state_dict(), "cfg": lm.cfg.__dict__, "name": name, "token_budget": budget, "steps": step}, path
    )


def train(name: str) -> None:
    """Train the condition's model, logging every 50 steps and validating with an interim checkpoint every 1000."""
    on = model.device()
    streams = {
        s: np.memmap(config.STREAMS / name / f"{s}.bin", dtype=np.uint16, mode="r")
        for s in ("train", "val_uk", "val_en")
    }
    if len(streams["train"]) < config.TOKEN_BUDGET:
        raise ValueError(f"{name}: {len(streams['train'])} training tokens, fewer than the budget")
    torch.manual_seed(config.SEED)
    vocab = json.loads((config.STREAMS / "stats.json").read_text())[name]["vocab"]
    lm = model.LM(model.Config(vocab_size=vocab, **config.MODEL)).to(on)
    steps = config.TOKEN_BUDGET // TOKENS_PER_STEP
    opt = torch.optim.AdamW(lm.parameters(), lr=config.LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8)
    rng = np.random.default_rng(config.SEED)
    config.LOGS.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with (config.LOGS / f"{name}.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            for group in opt.param_groups:
                group["lr"] = learning_rate(step, steps)
            for _ in range(config.ACCUMULATE):
                loss = lm(*batch(streams["train"], config.BATCH, rng, on))[1]
                (loss / config.ACCUMULATE).backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 50 == 0 or step == steps:
                record = {
                    "step": step,
                    "loss": loss.item(),
                    "lr": learning_rate(step, steps),
                    "elapsed": round(time.time() - start),
                }
                if step % 1000 == 0 or step == steps:
                    record |= {s: validation_loss(lm, streams[s], on) for s in ("val_uk", "val_en")}
                    save(lm, name, step, step * TOKENS_PER_STEP, final=False)
                    if on == "mps":
                        torch.mps.empty_cache()
                    logger.info("%s: step %d of %d, %s", name, step, steps, record)
                log.write(json.dumps(record) + "\n")
                log.flush()
    save(lm, name, steps, config.TOKEN_BUDGET, final=True)


def main() -> None:
    """Train the condition named on the command line, or every trained condition, unless its checkpoint exists."""
    ua_token_optimizer.log.setup()
    config.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or config.TRAINED:
        if (config.CHECKPOINTS / f"{name}.pt").exists():
            logger.info("%s: trained", name)
        else:
            train(name)


if __name__ == "__main__":
    main()
