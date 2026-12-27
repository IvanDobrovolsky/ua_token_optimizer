"""Regenerate the romanization and cross-language script tables from the
dictionary benchmark, reporting per-tokenizer results rather than a single
tokenizer's verdict generalised to all.

The published version stated that tokenization efficiency favours the
web-dominant script "in every case" and "across all five tested languages".
That holds for o200k, which the Table 3 caption scoped to, but the abstract
and discussion dropped the scoping. Recomputed across all six tokenizers,
Kazakh disagrees on four of six.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset_release/study02_dictionary_benchmark"
OUT = ROOT / "09_study2_v2/results"; OUT.mkdir(parents=True, exist_ok=True)

LANGS = ["ukrainian", "serbian", "moldovan", "kazakh", "azerbaijani"]
WEB_DOMINANT = {"ukrainian": "Cyrillic", "serbian": "Latin", "moldovan": "Latin",
                "kazakh": "Cyrillic", "azerbaijani": "Latin"}

def main():
    rows = []
    for L in LANGS:
        d = pd.read_parquet(SRC / f"{L}.parquet")
        p = d.pivot_table(index="tokenizer", columns="script", values="tokens")
        for tk, r in p.iterrows():
            if "latin" not in r or "cyrillic" not in r: continue
            if pd.isna(r["latin"]) or pd.isna(r["cyrillic"]): continue
            rows.append({"language": L.capitalize(), "tokenizer": tk,
                         "cyrillic_tokens": int(r["cyrillic"]), "latin_tokens": int(r["latin"]),
                         "cyrillic_penalty_pct": round(100*(r["cyrillic"]-r["latin"])/r["latin"], 1),
                         "cheaper": "Cyrillic" if r["cyrillic"] < r["latin"] else "Latin",
                         "web_dominant": WEB_DOMINANT[L]})
    df = pd.DataFrame(rows)
    df["agrees_with_web"] = df.cheaper == df.web_dominant
    df.to_csv(OUT / "script_matrix.csv", index=False)

    print("=== Cyrillic penalty %, positive = Cyrillic costs more tokens ===")
    print(df.pivot(index="language", columns="tokenizer", values="cyrillic_penalty_pct").to_string())
    print("\n=== Agreement with the web-dominant-script hypothesis ===")
    a = df.groupby("language").agrees_with_web.agg(["sum", "count"])
    a["web_dominant"] = a.index.map(lambda L: WEB_DOMINANT[L.lower()])
    print(a.to_string())

    # Ukrainian romanization systems, from the full CSV
    csv = SRC / "romanization_full.csv"
    if csv.exists():
        r = pd.read_csv(csv)
        print(f"\n=== romanization_full.csv: {r.shape} {list(r.columns)} ===")
        print(r.head(12).to_string(index=False))
        r.to_csv(OUT / "ukrainian_romanization.csv", index=False)

if __name__ == "__main__":
    main()
