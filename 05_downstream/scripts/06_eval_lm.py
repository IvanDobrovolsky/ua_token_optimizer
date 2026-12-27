"""Evaluate the trained LMs with tokenizer-agnostic metrics.

Token-level perplexity is not comparable across tokenizers, so the primary
metric is bits per byte:

    BPB = (sum of predicted-token NLL in nats / ln 2) / (UTF-8 bytes those tokens cover)

Every model is scored on the *same raw text*, each using its own tokenizer, so
the comparison is well defined regardless of vocabulary.

Also reported:
  * bits per character (same quantity, per Unicode codepoint)
  * SIB-200 topic classification after identical fine-tuning (uk and en are
    translations of the same 1,004 sentences, so content is held constant)
  * Belebele multiple choice by length-normalised likelihood (zero-shot)
  * effective context: characters of text that fit in a 1024-token window
"""
import os, sys, json, math
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "lm"))
from model import LM, Cfg
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
from tokenizers import Tokenizer

WORK = ROOT / "heldout"
CKPT = ROOT / "checkpoints"; OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
SEQ = 512  # overwritten per checkpoint in load_model
EVAL_CHARS = int(os.environ.get("EVAL_CHARS", "1500000"))


def load_model(name):
    global SEQ
    f = CKPT / f"{name}.pt"
    if not f.exists(): f = CKPT / f"{name}.interim.pt"
    d = torch.load(f, map_location="cpu", weights_only=False)
    SEQ = d["cfg"]["seq_len"]
    m = LM(Cfg(**d["cfg"])); m.load_state_dict(d["model"]); m.to(DEV).eval()
    tok = Tokenizer.from_file(str(ROOT / "tokenizers" / f"{name}.json"))
    return m, tok, d


def test_texts():
    t = {}
    for lang in ["uk", "en"]:
        t[f"fineweb_{lang}"] = (WORK / f"heldout_{lang}.txt").read_text(
            encoding="utf-8", errors="ignore")[-EVAL_CHARS:]
    bruk = REPO / "01_tokenizer_benchmark/data/bruk/data"
    parts = []
    for f in ["good", "so-so"]:
        d = bruk / f
        if d.exists():
            parts += [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(d.glob("*.txt"))]
    t["bruk_uk"] = "\n".join(parts)[:EVAL_CHARS]
    import nltk; nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    t["brown_en"] = " ".join(" ".join(s) for s in brown.sents())[:EVAL_CHARS]
    return t


@torch.no_grad()
def bits_per_byte(model, tok, text):
    """Exact BPB: NLL of every predicted token / bytes that those tokens cover."""
    ids = tok.encode(text).ids
    n_blocks = len(ids) // SEQ
    if n_blocks == 0: return None
    total_nll = 0.0; total_bytes = 0; total_chars = 0; total_pred = 0
    for b in range(n_blocks):
        block = ids[b * SEQ:(b + 1) * SEQ]
        x = torch.tensor([block[:-1]], device=DEV)
        y = torch.tensor([block[1:]], device=DEV)
        logits, _ = model(x)
        nll = F.cross_entropy(logits[0].float(), y[0], reduction="sum")
        total_nll += float(nll)
        # bytes/chars covered by the *predicted* tokens (block[1:])
        s = tok.decode(block[1:])
        total_bytes += len(s.encode("utf-8")); total_chars += len(s); total_pred += len(block) - 1
    return {
        "bits_per_byte": total_nll / math.log(2) / total_bytes,
        "bits_per_char": total_nll / math.log(2) / total_chars,
        "token_ppl": math.exp(total_nll / total_pred),
        "tokens": total_pred, "bytes": total_bytes, "chars": total_chars,
        "chars_per_token": total_chars / total_pred,
    }


# ── SIB-200 fine-tuning probe ────────────────────────────────────────────
class Clf(nn.Module):
    def __init__(self, lm, n_cls):
        super().__init__(); self.lm = lm
        self.head = nn.Linear(lm.cfg.d_model, n_cls)
    def forward(self, idx, mask):
        x = self.lm.emb(idx)
        for b in self.lm.blocks: x = b(x, self.lm._cos, self.lm._sin)
        x = self.lm.norm(x)
        m = mask.unsqueeze(-1).float()
        return self.head((x * m).sum(1) / m.sum(1).clamp(min=1))


def sib200(model, tok, lang_cfg, seed=0, epochs=12, lr=3e-4, maxlen=128):
    from datasets import load_dataset
    ds = load_dataset("Davlan/sib200", lang_cfg)
    labels = sorted(set(ds["train"]["category"])); l2i = {l: i for i, l in enumerate(labels)}
    def prep(split):
        ids = [tok.encode(t).ids[:maxlen] for t in ds[split]["text"]]
        X = np.zeros((len(ids), maxlen), np.int64); M = np.zeros((len(ids), maxlen), np.int64)
        for i, s in enumerate(ids): X[i, :len(s)] = s; M[i, :len(s)] = 1
        y = np.array([l2i[c] for c in ds[split]["category"]])
        return (torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(y))
    tr, va, te = prep("train"), prep("validation"), prep("test")
    torch.manual_seed(seed)
    import copy
    clf = Clf(copy.deepcopy(model), len(labels)).to(DEV)
    # prime the RoPE cache on the right device
    clf.lm(torch.zeros(1, maxlen, dtype=torch.long, device=DEV))
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=0.01)
    best, best_te = 0.0, 0.0
    for ep in range(epochs):
        clf.train(); perm = torch.randperm(len(tr[2]))
        for i in range(0, len(perm), 16):
            j = perm[i:i + 16]
            x, m, y = tr[0][j].to(DEV), tr[1][j].to(DEV), tr[2][j].to(DEV)
            loss = F.cross_entropy(clf(x, m), y)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        clf.eval()
        with torch.no_grad():
            def acc(s):
                p = []
                for i in range(0, len(s[2]), 32):
                    p.append(clf(s[0][i:i+32].to(DEV), s[1][i:i+32].to(DEV)).argmax(-1).cpu())
                return float((torch.cat(p) == s[2]).float().mean())
            a_va, a_te = acc(va), acc(te)
            if a_va >= best: best, best_te = a_va, a_te
    del clf; torch.mps.empty_cache()
    return {"val_acc": best, "test_acc": best_te, "n_classes": len(labels)}


@torch.no_grad()
def belebele(model, tok, lang, n=None):
    from datasets import load_dataset
    ds = load_dataset("facebook/belebele", lang)["test"]
    if n: ds = ds.select(range(min(n, len(ds))))
    correct = 0
    for ex in ds:
        ctx = f"{ex['flores_passage']}\n{ex['question']}\n"
        scores = []
        for k in ["mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"]:
            c = tok.encode(ctx).ids[-(SEQ - 64):]
            a = tok.encode(ex[k]).ids
            ids = (c + a)[-SEQ:]
            if len(a) == 0 or len(ids) < 2: scores.append(1e9); continue
            x = torch.tensor([ids[:-1]], device=DEV); y = torch.tensor([ids[1:]], device=DEV)
            logits, _ = model(x)
            na = min(len(a), len(ids) - 1)
            nll = F.cross_entropy(logits[0, -na:].float(), y[0, -na:], reduction="sum")
            scores.append(float(nll) / math.log(2) / max(1, len(tok.decode(a).encode())))
        if int(np.argmin(scores)) == int(ex["correct_answer_num"]) - 1: correct += 1
    return {"acc": correct / len(ds), "n": len(ds)}


def main():
    # Default to completed runs only. An interim checkpoint is a partially
    # trained model; including one silently would break the matched-budget
    # design that the whole comparison rests on.
    names = sys.argv[1:] or sorted(p.stem for p in CKPT.glob("*.pt")
                                   if not p.name.endswith(".interim.pt"))
    if not names:
        sys.exit("no completed checkpoints in " + str(CKPT))
    budgets = {}
    for n in names:
        d = torch.load(CKPT / f"{n}.pt", map_location="cpu", weights_only=False)
        budgets[n] = d["token_budget"]
    if len(set(budgets.values())) > 1:
        sys.exit(f"token budgets differ across conditions, comparison invalid: {budgets}")
    print(f"evaluating {len(names)} conditions at a matched budget of "
          f"{next(iter(budgets.values()))/1e6:.0f}M tokens: {', '.join(names)}", flush=True)
    texts = test_texts()
    rows = []
    for name in names:
        model, tok, meta = load_model(name)
        r = {"model": name, "vocab": model.cfg.vocab_size,
             "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
             "non_emb_M": round(model.n_params() / 1e6, 2),
             "token_budget": meta["token_budget"], "steps": meta["steps"]}
        for tname, text in texts.items():
            m = bits_per_byte(model, tok, text)
            if not m: continue
            r[f"{tname}__bpb"] = round(m["bits_per_byte"], 4)
            r[f"{tname}__bpc"] = round(m["bits_per_char"], 4)
            r[f"{tname}__ppl"] = round(m["token_ppl"], 2)
            r[f"{tname}__cpt"] = round(m["chars_per_token"], 3)
        r["ctx_chars_per_1k_tokens_uk"] = round(r["fineweb_uk__cpt"] * 1024)
        r["ctx_chars_per_1k_tokens_en"] = round(r["fineweb_en__cpt"] * 1024)
        print(f'{name}: uk_bpb={r["fineweb_uk__bpb"]:.4f} en_bpb={r["fineweb_en__bpb"]:.4f} '
              f'bruk_bpb={r["bruk_uk__bpb"]:.4f} brown_bpb={r["brown_en__bpb"]:.4f}', flush=True)
        for lang, cfg in [("uk", "ukr_Cyrl"), ("en", "eng_Latn")]:
            accs = [sib200(model, tok, cfg, seed=s) for s in range(3)]
            r[f"sib200_{lang}_test"] = round(float(np.mean([a["test_acc"] for a in accs])), 4)
            r[f"sib200_{lang}_test_sd"] = round(float(np.std([a["test_acc"] for a in accs])), 4)
        print(f'  sib200 uk={r["sib200_uk_test"]:.3f}+-{r["sib200_uk_test_sd"]:.3f} '
              f'en={r["sib200_en_test"]:.3f}+-{r["sib200_en_test_sd"]:.3f}', flush=True)
        for lang, cfg in [("uk", "ukr_Cyrl"), ("en", "eng_Latn")]:
            b = belebele(model, tok, cfg)
            r[f"belebele_{lang}"] = round(b["acc"], 4); r[f"belebele_{lang}_n"] = b["n"]
        print(f'  belebele uk={r["belebele_uk"]:.3f} en={r["belebele_en"]:.3f}', flush=True)
        rows.append(r)
        json.dump(rows, open(OUT / "lm_eval.json", "w"), indent=1)
        del model; torch.mps.empty_cache()
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "lm_eval.csv", index=False)
    print(f"\nwrote {OUT/'lm_eval.csv'}")

if __name__ == "__main__":
    main()
