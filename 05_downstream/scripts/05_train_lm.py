"""Train one small LM per tokenizer condition under a matched token budget.

Architecture, optimizer, schedule, sequence length and vocabulary size are
identical across conditions. The only difference is which tokenizer produced
the training stream -- and every stream comes from the same underlying
characters in the same order (see 03_prepare_lm_data.py).

Matched token budget means matched compute: each model performs the same
number of forward/backward passes over the same number of tokens. A tokenizer
that packs more text into those tokens therefore gets to see more text, which
is precisely the advantage under test.

Run: venv/bin/python 05_downstream/scripts/05_train_lm.py <tok_name> [...]
"""
import os, sys, json, math, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lm"))
from model import LM, Cfg

DATA = ROOT / "lm_data"
CKPT = ROOT / "checkpoints"; CKPT.mkdir(exist_ok=True)
LOGS = ROOT / "logs"; LOGS.mkdir(exist_ok=True)

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
TOKEN_BUDGET = int(float(os.environ.get("TOKEN_BUDGET_M", "120")) * 1_000_000)
BATCH = int(os.environ.get("BATCH", "16"))
SEQ = int(os.environ.get("SEQ", "512"))
N_LAYER = int(os.environ.get("N_LAYER", "6"))
D_MODEL = int(os.environ.get("D_MODEL", "384"))
N_HEAD = int(os.environ.get("N_HEAD", "6"))
D_FF = int(os.environ.get("D_FF", "1024"))
ACCUM = int(os.environ.get("ACCUM", "2"))
LR = float(os.environ.get("LR", "6e-4"))
WARMUP = 0.02
SEED = 1337


def get_batch(arr, bs, seq, rng):
    ix = rng.integers(0, len(arr) - seq - 1, size=bs)
    x = np.stack([arr[i:i + seq] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1:i + 1 + seq] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(DEV), torch.from_numpy(y).to(DEV)


@torch.no_grad()
def eval_split(model, arr, seq, n_batches=40, bs=8, seed=0):
    model.eval(); rng = np.random.default_rng(seed); tot = 0.0
    for _ in range(n_batches):
        x, y = get_batch(arr, bs, seq, rng)
        _, loss = model(x, y)
        tot += float(loss)
    model.train()
    return tot / n_batches


def train_one(name):
    out = CKPT / f"{name}.pt"
    logf = LOGS / f"lm_{name}.jsonl"
    stats = json.load(open(DATA / "stats.json"))[name]
    if out.exists():
        print(f"{name}: checkpoint exists, skipping"); return

    tr = np.memmap(DATA / name / "train.bin", dtype=np.uint16, mode="r")
    vu = np.memmap(DATA / name / "val_uk.bin", dtype=np.uint16, mode="r")
    ve = np.memmap(DATA / name / "val_en.bin", dtype=np.uint16, mode="r")
    assert len(tr) >= TOKEN_BUDGET, f"{name}: only {len(tr):,} train tokens < budget {TOKEN_BUDGET:,}"

    torch.manual_seed(SEED); np.random.seed(SEED)
    cfg = Cfg(vocab_size=stats["vocab"], seq_len=SEQ, n_layer=N_LAYER,
              d_model=D_MODEL, n_head=N_HEAD, d_ff=D_FF)
    model = LM(cfg).to(DEV)
    steps = TOKEN_BUDGET // (BATCH * SEQ * ACCUM)
    warm = max(10, int(steps * WARMUP))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.1, eps=1e-8)

    def lr_at(s):
        if s < warm: return LR * s / warm
        p = (s - warm) / max(1, steps - warm)
        return 0.1 * LR + 0.9 * LR * 0.5 * (1 + math.cos(math.pi * p))

    rng = np.random.default_rng(SEED)
    print(f"{name}: vocab={cfg.vocab_size:,} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"non-emb={model.n_params()/1e6:.1f}M steps={steps:,} budget={TOKEN_BUDGET/1e6:.0f}M tok "
          f"train_pool={len(tr)/1e6:.0f}M tok", flush=True)
    fh = open(logf, "w"); t0 = time.time(); last_el = 0.0
    for s in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = lr_at(s)
        for _ in range(ACCUM):
            x, y = get_batch(tr, BATCH, SEQ, rng)
            _, loss = model(x, y)
            (loss / ACCUM).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if s % 50 == 0 or s == steps:
            el = time.time() - t0
            tps = s * BATCH * SEQ * ACCUM / el
            inst = 50 * BATCH * SEQ * ACCUM / max(1e-9, el - last_el); last_el = el
            rec = {"step": s, "loss": float(loss), "lr": lr_at(s),
                   "tok_s": round(tps), "tok_s_inst": round(inst), "elapsed": round(el)}
            if s % 1000 == 0 or s == steps:
                rec["val_uk"] = eval_split(model, vu, SEQ)
                rec["val_en"] = eval_split(model, ve, SEQ)
                print(f"  {name} step {s}/{steps} loss={loss:.3f} val_uk={rec['val_uk']:.3f} "
                      f"val_en={rec['val_en']:.3f} {inst:,.0f} tok/s (inst) "
                      f"eta={(steps-s)/max(1,inst/(BATCH*SEQ*ACCUM))/60:.0f}m", flush=True)
                # interim checkpoint: a stall must not cost the whole run
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "name": name,
                            "token_budget": s * BATCH * SEQ * ACCUM, "steps": s},
                           CKPT / f"{name}.interim.pt")
                torch.mps.empty_cache()
            fh.write(json.dumps(rec) + "\n"); fh.flush()
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "name": name,
                "token_budget": TOKEN_BUDGET, "steps": steps}, out)
    fh.close()
    print(f"{name}: saved {out} ({(time.time()-t0)/60:.0f} min)", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        train_one(n)
