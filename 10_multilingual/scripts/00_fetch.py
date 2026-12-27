"""Fetch a multilingual corpus from FineWeb-2 (plus FineWeb for English).

The bilingual tokenizer in 05_downstream/ answers whether allocation matters
when only two languages compete. Production tokenizers serve a hundred or more,
so the question a vendor actually faces is what Ukrainian allocation does inside
a realistic multilingual budget, and what it costs the other languages. This
fetches the corpus for that experiment.

Ten languages spanning three scripts, chosen so that Ukrainian has both
script-mates (Russian, Bulgarian) and unrelated competitors:

  Cyrillic  ukr_Cyrl  rus_Cyrl  bul_Cyrl
  Latin     eng       deu_Latn  fra_Latn  spa_Latn  pol_Latn
  Other     cmn_Hani (Han)      arb_Arab (Arabic)

Run: MB_PER_LANG=500 venv/bin/python 10_multilingual/scripts/00_fetch.py
"""
import os, sys, json, time, gc
from pathlib import Path
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus"
MB = int(os.environ.get("MB_PER_LANG", "500"))
TARGET = MB * 1024**2
SHARD = 256 * 1024**2

LANGS = {
    "en":  ("HuggingFaceFW/fineweb",   "sample/10BT/"),
    "uk":  ("HuggingFaceFW/fineweb-2", "data/ukr_Cyrl/train/"),
    "ru":  ("HuggingFaceFW/fineweb-2", "data/rus_Cyrl/train/"),
    "bg":  ("HuggingFaceFW/fineweb-2", "data/bul_Cyrl/train/"),
    "de":  ("HuggingFaceFW/fineweb-2", "data/deu_Latn/train/"),
    "fr":  ("HuggingFaceFW/fineweb-2", "data/fra_Latn/train/"),
    "es":  ("HuggingFaceFW/fineweb-2", "data/spa_Latn/train/"),
    "pl":  ("HuggingFaceFW/fineweb-2", "data/pol_Latn/train/"),
    "zh":  ("HuggingFaceFW/fineweb-2", "data/cmn_Hani/train/"),
    "ar":  ("HuggingFaceFW/fineweb-2", "data/arb_Arab/train/"),
}

api = HfApi(token=os.environ["HF_TOKEN"])

def fetch(lang):
    repo, prefix = LANGS[lang]
    d = OUT / lang; d.mkdir(parents=True, exist_ok=True)
    mpath = d / "_manifest.json"
    man = json.load(open(mpath)) if mpath.exists() else {"files": [], "bytes": 0, "shards": 0}
    if man["bytes"] >= TARGET:
        print(f"[{lang}] have {man['bytes']/1024**2:.0f} MB", flush=True); return
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(".parquet"))
    total, sidx = man["bytes"], man["shards"]
    fh = open(d / f"shard_{sidx:04d}.txt", "w", encoding="utf-8"); sidx += 1; cur = 0
    for f in files:
        if f in man["files"] or total >= TARGET: continue
        t0 = time.time()
        p = hf_hub_download(repo, f, repo_type="dataset", token=os.environ["HF_TOKEN"])
        pf = pq.ParquetFile(p); got = 0
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if not t: continue
                s = t.replace("\x00", "") + "\n\n"
                fh.write(s); n = len(s.encode()); cur += n; got += n; total += n
            if cur >= SHARD:
                fh.close(); fh = open(d / f"shard_{sidx:04d}.txt", "w", encoding="utf-8")
                sidx += 1; cur = 0
            if total >= TARGET: break
        del pf; gc.collect()
        man["files"].append(f); man["bytes"] = total; man["shards"] = sidx
        json.dump(man, open(mpath, "w"))
        try: os.remove(p)
        except OSError: pass
        print(f"[{lang}] +{got/1024**2:.0f} MB -> {total/1024**2:.0f} MB ({time.time()-t0:.0f}s)", flush=True)
        if total >= TARGET: break
    fh.close()
    print(f"[{lang}] DONE {total/1024**2:.0f} MB", flush=True)

for l in (sys.argv[1:] or list(LANGS)):
    fetch(l)
print("all languages fetched")
