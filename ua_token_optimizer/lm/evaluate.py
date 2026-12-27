"""Evaluate the trained models: bits per byte on shared raw texts, SIB-200 after fine-tuning, zero-shot Belebele."""

import copy
import logging
import math

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional

import ua_token_optimizer.allocation.config
import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer import corpora
from ua_token_optimizer.allocation import train
from ua_token_optimizer.lm import config, model

logger = logging.getLogger(__name__)
ON = model.device()


def texts() -> dict[str, str]:
    """Return the end of each held-out FineWeb text and the start of BrUK's good and so-so tiers and of Brown."""
    n = config.EVAL_CHARS
    out = {
        f"fineweb_{lang}": train.held_out("bilingual", lang).read_text(encoding="utf-8", errors="ignore")[-n:]
        for lang in ("uk", "en")
    }
    return out | {
        "bruk_uk": "\n".join(corpora.bruk(("good", "so-so")))[:n],
        "brown_en": " ".join(corpora.brown_sentences())[:n],
    }


@torch.no_grad()
def bits_per_byte(lm: model.LM, tok: Tokenizer, text: str) -> dict[str, float]:
    """Return bits per byte and per character, token perplexity and characters per token of the predicted tokens."""
    seq = lm.cfg.seq_len
    ids = tok.encode(text).ids
    nll = n_bytes = n_chars = n_tokens = 0
    for b in range(len(ids) // seq):
        block = ids[b * seq : (b + 1) * seq]
        logits, _ = lm(torch.tensor([block[:-1]], device=ON))
        nll += float(functional.cross_entropy(logits[0].float(), torch.tensor(block[1:], device=ON), reduction="sum"))
        covered = tok.decode(block[1:])
        n_bytes, n_chars, n_tokens = n_bytes + len(covered.encode()), n_chars + len(covered), n_tokens + len(block) - 1
    return {
        "bpb": round(nll / math.log(2) / n_bytes, 4),
        "bpc": round(nll / math.log(2) / n_chars, 4),
        "ppl": round(math.exp(nll / n_tokens), 2),
        "cpt": round(n_chars / n_tokens, 3),
    }


class Classifier(nn.Module):
    """The language model with a linear head on its mean-pooled final hidden states."""

    def __init__(self, lm: model.LM, classes: int) -> None:
        super().__init__()
        self.lm = lm
        self.head = nn.Linear(lm.cfg.d_model, classes)

    def forward(self, idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the class logits of each padded sequence."""
        m = mask.unsqueeze(-1).float()
        return self.head((self.lm.hidden(idx) * m).sum(1) / m.sum(1).clamp(min=1))


def sib200_split(
    ds: dict, split: str, tok: Tokenizer, labels: list[str], maxlen: int = 128
) -> tuple[torch.Tensor, ...]:
    """Return a split's token ids padded to maxlen, their mask, and the label indices."""
    ids = [tok.encode(t).ids[:maxlen] for t in ds[split]["text"]]
    x, m = np.zeros((len(ids), maxlen), np.int64), np.zeros((len(ids), maxlen), np.int64)
    for i, s in enumerate(ids):
        x[i, : len(s)], m[i, : len(s)] = s, 1
    y = np.array([labels.index(c) for c in ds[split]["category"]])
    return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(y)


def accuracy(clf: Classifier, split: tuple[torch.Tensor, ...]) -> float:
    """Return the classifier's accuracy on a split, in batches of 32."""
    with torch.no_grad():
        predicted = [
            clf(split[0][i : i + 32].to(ON), split[1][i : i + 32].to(ON)).argmax(-1).cpu()
            for i in range(0, len(split[2]), 32)
        ]
    return float((torch.cat(predicted) == split[2]).float().mean())


def sib200(lm: model.LM, tok: Tokenizer, subset: str, seed: int, epochs: int = 12) -> float:
    """Return the SIB-200 test accuracy at the best validation epoch of a fine-tuned copy of the model."""
    ds = load_dataset(config.SIB200[0], subset, revision=config.SIB200[1])
    labels = sorted(set(ds["train"]["category"]))
    tr, va, te = (sib200_split(ds, s, tok, labels) for s in ("train", "validation", "test"))
    torch.manual_seed(seed)
    clf = Classifier(copy.deepcopy(lm), len(labels)).to(ON)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-4, weight_decay=0.01)
    best_val = best_test = 0.0
    for _ in range(epochs):
        clf.train()
        order = torch.randperm(len(tr[2]))
        for i in range(0, len(order), 16):
            j = order[i : i + 16]
            functional.cross_entropy(clf(tr[0][j].to(ON), tr[1][j].to(ON)), tr[2][j].to(ON)).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        clf.eval()
        val, test = accuracy(clf, va), accuracy(clf, te)
        if val >= best_val:
            best_val, best_test = val, test
    return best_test


@torch.no_grad()
def answer_cost(lm: model.LM, tok: Tokenizer, context: list[int], answer: str) -> float:
    """Return an answer's bits per byte after the passage and question, cut to the model's window."""
    seq = lm.cfg.seq_len
    a = tok.encode(answer).ids
    ids = (context[-(seq - 64) :] + a)[-seq:]
    if not a or len(ids) < 2:
        return 1e9
    logits, _ = lm(torch.tensor([ids[:-1]], device=ON))
    n = min(len(a), len(ids) - 1)
    nll = functional.cross_entropy(logits[0, -n:].float(), torch.tensor(ids[1:], device=ON)[-n:], reduction="sum")
    return float(nll) / math.log(2) / max(1, len(tok.decode(a).encode()))


def belebele(lm: model.LM, tok: Tokenizer, subset: str) -> tuple[float, int]:
    """Return the share of Belebele questions whose correct answer costs the fewest bits per byte, and their number."""
    ds = load_dataset(config.BELEBELE[0], subset, revision=config.BELEBELE[1])["test"]
    correct = 0
    for ex in ds:
        context = tok.encode(f"{ex['flores_passage']}\n{ex['question']}\n").ids
        costs = [answer_cost(lm, tok, context, ex[f"mc_answer{k}"]) for k in range(1, 5)]
        correct += int(np.argmin(costs)) == int(ex["correct_answer_num"]) - 1
    return correct / len(ds), len(ds)


def evaluate(name: str, evaluation: dict[str, str]) -> dict[str, float | str]:
    """Return one model's row: its size, bits per byte on every text, SIB-200 over three seeds and Belebele."""
    saved = torch.load(config.CHECKPOINTS / f"{name}.pt", map_location="cpu", weights_only=True)
    lm = model.LM(model.Config(**saved["cfg"]))
    lm.load_state_dict(saved["model"])
    lm.to(ON).eval()
    tok = Tokenizer.from_file(str(ua_token_optimizer.allocation.config.TOKENIZERS / "bilingual" / f"{name}.json"))
    row = {
        "model": name,
        "vocab": lm.cfg.vocab_size,
        "params_M": round(sum(p.numel() for p in lm.parameters()) / 1e6, 2),
        "non_emb_M": round(lm.n_params() / 1e6, 2),
        "token_budget": saved["token_budget"],
        "steps": saved["steps"],
    }
    for text_name, text in evaluation.items():
        row |= {f"{text_name}__{k}": v for k, v in bits_per_byte(lm, tok, text).items()}
    row |= {f"ctx_chars_per_1k_tokens_{lang}": round(row[f"fineweb_{lang}__cpt"] * 1024) for lang in ("uk", "en")}
    for lang, subset in (("uk", "ukr_Cyrl"), ("en", "eng_Latn")):
        scores = [sib200(lm, tok, subset, seed) for seed in range(3)]
        row |= {
            f"sib200_{lang}_test": round(float(np.mean(scores)), 4),
            f"sib200_{lang}_test_sd": round(float(np.std(scores)), 4),
        }
    for lang, subset in (("uk", "ukr_Cyrl"), ("en", "eng_Latn")):
        row[f"belebele_{lang}"], row[f"belebele_{lang}_n"] = belebele(lm, tok, subset)
        row[f"belebele_{lang}"] = round(row[f"belebele_{lang}"], 4)
    logger.info("%s: %s", name, row)
    return row


def main() -> None:
    """Evaluate every model whose training finished, if all trained on the same token budget."""
    ua_token_optimizer.log.setup()
    names = [n for n in config.CONDITIONS if (config.CHECKPOINTS / f"{n}.pt").exists()]
    budgets = {
        torch.load(config.CHECKPOINTS / f"{n}.pt", map_location="cpu", weights_only=True)["token_budget"] for n in names
    }
    if len(budgets) != 1:
        raise ValueError(f"the finished models do not share one token budget: {budgets}")
    evaluation = texts()
    rows = [evaluate(name, evaluation) for name in names]
    pd.DataFrame(rows).to_csv(ua_token_optimizer.config.RESULTS / "lm_eval.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
