"""Study 3, rebuilt: retrieval, compression, and token accounting.

Two changes from the published version:

  * the knowledge base is de-duplicated (789 distinct products, not 1,536 rows
    covering 768), so retrieved contexts no longer contain each product twice;
  * LLMLingua-2 is compared against five simpler compression baselines at the
    same target rate, which reviewer SrR31 asked for. Without a baseline it is
    impossible to tell whether the reported saving is specific to LLMLingua-2
    or is just what any compressor achieves at rate 0.5.

Outputs 07_rag_v2/results/{contexts.parquet, token_comparison.parquet,
compression_methods.parquet}.
"""
import os, re, sys, json, random
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "07_rag_v2/data"
OUT = ROOT / "07_rag_v2/results"; OUT.mkdir(parents=True, exist_ok=True)
RATE = float(os.environ.get("RATE", "0.5"))
SEED = 42
TOP_K = {"price": 5, "cheapest": 10, "expensive": 10, "compare": 3,
         "brand": 10, "budget": 10, "top3": 15}

import tiktoken
from transformers import AutoTokenizer
ENC = tiktoken.get_encoding("o200k_base")
def ntok(s): return len(ENC.encode_ordinary(s))

TOKENIZERS = {}
def load_tokenizers():
    TOKENIZERS["o200k_base"] = ENC
    for k, n in [("llama4", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
                 ("gemma4", "google/gemma-4-E4B-it"),
                 ("qwen3.5", "Qwen/Qwen3.5-4B"),
                 ("mistral", "mistralai/Mistral-Small-24B-Instruct-2501"),
                 ("grok", "Xenova/grok-1-tokenizer")]:
        TOKENIZERS[k] = AutoTokenizer.from_pretrained(n, token=os.environ["HF_TOKEN"])

def count(key, s):
    t = TOKENIZERS[key]
    if hasattr(t, "encode_ordinary"): return len(t.encode_ordinary(s))
    return len(t.encode(s, add_special_tokens=False))

STOP = set("""і й та а але або чи що як який яка яке які цей ця це ці той те ті
у в на з із зі до від для про за під над при без через по о об же ж бо адже тому
тож отже також ще вже навіть лише тільки саме дуже досить майже зовсім взагалі
є був була було були буде будуть має мають можна треба щоб якщо коли де куди
він вона воно вони його її їх йому їй ним нею них ми ви я ти мене тебе нас вас
не ні так ось от усе все всі весь вся""".split())

def m_none(ctx, q, **kw): return ctx

def m_truncate(ctx, q, **kw):
    ids = ENC.encode_ordinary(ctx); return ENC.decode(ids[: max(1, int(len(ids) * RATE))])

def m_random(ctx, q, qi=0, **kw):
    rng = random.Random(SEED + qi); ids = ENC.encode_ordinary(ctx)
    keep = sorted(rng.sample(range(len(ids)), max(1, int(len(ids) * RATE))))
    return ENC.decode([ids[i] for i in keep])

def m_stopword(ctx, q, **kw):
    """Delete Ukrainian function words until the target rate; never touch digits."""
    toks = re.findall(r"\S+|\s+", ctx)
    cand = [i for i, t in enumerate(toks) if t.strip() and not re.search(r"\d", t)
            and re.sub(r"\W", "", t).lower() in STOP]
    target = ntok(ctx) * (1 - RATE); out = list(toks); dropped = 0
    for i in cand:
        if dropped >= target: break
        dropped += ntok(toks[i]); out[i] = ""
    return re.sub(r"[ \t]{2,}", " ", "".join(out))

def m_fieldprune(ctx, q, **kw):
    """Domain baseline: keep only lines carrying a structured field."""
    keep = re.compile(r"(Товар|Ціна|Бренд|Рейтинг|відгук|Продавець|Наявн|грн)", re.I)
    return "\n".join(l for l in ctx.split("\n") if keep.search(l) or re.search(r"\d{3,}", l))

def m_extractive(ctx, q, emb=None, **kw):
    """Query-aware: rank product blocks by cosine similarity, keep until budget."""
    blocks = [b for b in ctx.split("\n\n") if b.strip()]
    if len(blocks) <= 1: return m_truncate(ctx, q)
    E = emb.encode(blocks, show_progress_bar=False)
    qe = emb.encode([q["uk"]], show_progress_bar=False)[0]
    sim = E @ qe / (np.linalg.norm(E, axis=1) * np.linalg.norm(qe) + 1e-9)
    budget = int(ntok(ctx) * RATE); used = 0; keep = []
    for i in np.argsort(-sim):
        c = ntok(blocks[i])
        if used + c > budget and keep: break
        keep.append(i); used += c
    return "\n\n".join(blocks[i] for i in sorted(keep))

METHODS = {"none": m_none, "truncate": m_truncate, "random": m_random,
           "stopword": m_stopword, "fieldprune": m_fieldprune, "extractive": m_extractive}

def check(q, text):
    """String-level retention of the expected value(s)."""
    exp, t = q["expected"], q["type"]; low = (text or "").lower()
    if t in ("price", "cheapest", "expensive"): return str(exp["price"]) in text
    if t == "top3":   return all(str(p["price"]) in text for p in exp)
    if t == "budget": return any(str(p["price"]) in text for p in exp)
    if t == "compare":
        return str(exp["p1_rating"]) in text and str(exp["p2_rating"]) in text
    if t == "brand":  return exp["brand"].lower() in low
    return False

def main():
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    kb = pd.read_parquet(DATA / "knowledge_base.parquet")
    queries = json.load(open(DATA / "queries.json"))
    assert kb.id.is_unique, "KB is not de-duplicated"
    print(f"KB {len(kb)} products | {len(queries)} queries", flush=True)

    emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kb_emb = emb.encode(kb.text.tolist(), show_progress_bar=False)
    load_tokenizers()
    from llmlingua import PromptCompressor
    comp = PromptCompressor("microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                            use_llmlingua2=True, device_map="cpu")

    ctx_rows, meth_rows, tok_rows = [], [], []
    for qi, q in enumerate(queries):
        k = TOP_K.get(q["type"], 10)
        s = cosine_similarity(emb.encode([q["uk"]], show_progress_bar=False), kb_emb)[0]
        top = np.argsort(s)[-k:][::-1]
        ctx = "\n\n".join(f"[Товар {i+1}]\n{kb.iloc[j].text}" for i, j in enumerate(top))
        retr = check(q, ctx)
        ctx_rows.append({"query_id": qi, "type": q["type"], "category": q["category"],
                         "top_k": k, "context": ctx, "retrievable": retr,
                         "n_unique_products": len(set(kb.iloc[top].id))})

        outs = {n: f(ctx, q, qi=qi, emb=emb) for n, f in METHODS.items()}
        try:
            outs["llmlingua2"] = comp.compress_prompt(context=[ctx], rate=RATE)["compressed_prompt"]
        except Exception:
            outs["llmlingua2"] = ctx
        base = ntok(ctx)
        for n, txt in outs.items():
            meth_rows.append({"query_id": qi, "type": q["type"], "method": n,
                              "tokens": ntok(txt), "base_tokens": base,
                              "rate": ntok(txt) / base, "retained": check(q, txt),
                              "retrievable": retr, "text": txt})
        # per-tokenizer counts, raw vs LLMLingua-2 (the paper's Table 4)
        row = {"query_id": qi, "type": q["type"], "context_chars": len(ctx), "retrievable": retr}
        for key in TOKENIZERS:
            row[f"tokens_{key}"] = count(key, ctx)
            row[f"compressed_{key}"] = count(key, outs["llmlingua2"])
        tok_rows.append(row)
        if qi % 20 == 0: print(f"  {qi}/{len(queries)}", flush=True)

    pd.DataFrame(ctx_rows).to_parquet(OUT / "contexts.parquet", index=False)
    pd.DataFrame(meth_rows).to_parquet(OUT / "compression_methods.parquet", index=False)
    tc = pd.DataFrame(tok_rows); tc.to_parquet(OUT / "token_comparison.parquet", index=False)

    print("\n=== Table 4: LLMLingua-2 token reduction per tokenizer ===")
    for key in TOKENIZERS:
        a, b = tc[f"tokens_{key}"], tc[f"compressed_{key}"]
        print(f"  {key:12} raw={a.mean():7.1f}  comp={b.mean():7.1f}  "
              f"per-query mean reduction={100*(1-(b/a).mean()):5.2f}%  "
              f"total reduction={100*(1-b.sum()/a.sum()):5.2f}%")

    md = pd.DataFrame(meth_rows); ev = md[md.retrievable]
    print(f"\n=== Compression methods (evaluable queries n={ev.query_id.nunique()}) ===")
    g = ev.groupby("method").agg(mean_rate=("rate", "mean"), retained=("retained", "sum"),
                                 n=("query_id", "size")).reset_index()
    g["reduction_%"] = (100 * (1 - g.mean_rate)).round(1)
    g["retention_%"] = (100 * g.retained / g.n).round(1)
    print(g.sort_values("retention_%", ascending=False)[
        ["method", "n", "reduction_%", "retention_%"]].to_string(index=False))

if __name__ == "__main__":
    main()
