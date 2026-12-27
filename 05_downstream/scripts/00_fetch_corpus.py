"""Fetch matched Ukrainian/English web corpora for tokenizer + LM training.

Both corpora come from the same FineWeb processing pipeline (CommonCrawl,
identical filtering and dedup), so the UK/EN comparison is not confounded by
corpus construction:
  UK: HuggingFaceFW/fineweb-2  data/ukr_Cyrl/train
  EN: HuggingFaceFW/fineweb    sample/10BT

Parquet shards are streamed row-group by row-group (they reach ~5 GB) and
written out as plain UTF-8 text shards of at most SHARD_MB, stopping at
TARGET_GB per language.
"""
import os, sys, json, time, gc
from pathlib import Path
os.environ.setdefault("HF_TOKEN", open("/etc/secrets/hf").read().strip())
from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus"
TARGET = int(float(os.environ.get("TARGET_GB", "3.0")) * 1024**3)
SHARD = int(os.environ.get("SHARD_MB", "256")) * 1024**2

api = HfApi(token=os.environ["HF_TOKEN"])
SPECS = {
    "uk": ("HuggingFaceFW/fineweb-2", "data/ukr_Cyrl/train/"),
    "en": ("HuggingFaceFW/fineweb",   "sample/10BT/"),
}

def fetch(lang):
    repo, prefix = SPECS[lang]
    outdir = OUT / lang; outdir.mkdir(parents=True, exist_ok=True)
    mpath = outdir / "_manifest.json"
    man = json.load(open(mpath)) if mpath.exists() else {"files": [], "bytes": 0, "shards": 0}
    if man["bytes"] >= TARGET:
        print(f"[{lang}] have {man['bytes']/1024**3:.2f} GB, done", flush=True); return
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(".parquet"))
    print(f"[{lang}] {len(files)} parquet files in {repo}/{prefix}", flush=True)

    total = man["bytes"]; sidx = man["shards"]
    fh = None; cur = 0
    def open_shard():
        nonlocal fh, cur, sidx
        if fh: fh.close()
        p = outdir / f"shard_{sidx:04d}.txt"
        sidx += 1; cur = 0
        return open(p, "w", encoding="utf-8")

    fh = open_shard()
    for f in files:
        if f in man["files"] or total >= TARGET: continue
        t0 = time.time()
        p = hf_hub_download(repo, f, repo_type="dataset", token=os.environ["HF_TOKEN"])
        pf = pq.ParquetFile(p)
        got = 0
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if not t: continue
                s = t.replace("\x00", "") + "\n\n"
                fh.write(s)
                n = len(s.encode()); cur += n; got += n; total += n
            if cur >= SHARD: fh = open_shard()
            if total >= TARGET: break
        del pf; gc.collect()
        man["files"].append(f); man["bytes"] = total; man["shards"] = sidx
        json.dump(man, open(mpath, "w"))
        try: os.remove(p)
        except OSError: pass
        print(f"[{lang}] {Path(f).name}: +{got/1024**3:.2f} GB -> total {total/1024**3:.2f} GB ({time.time()-t0:.0f}s)", flush=True)
        if total >= TARGET: break
    if fh: fh.close()
    print(f"[{lang}] DONE {total/1024**3:.2f} GB, {sidx} shards", flush=True)

for lang in sys.argv[1:] or ["uk", "en"]:
    fetch(lang)
