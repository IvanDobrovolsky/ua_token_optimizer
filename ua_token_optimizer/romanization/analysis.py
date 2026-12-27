"""The checks and correlations behind the romanization findings: split agreement, coverage, parity and web shares."""

import json
import logging

import pandas as pd
from scipy import stats

import ua_token_optimizer.config
import ua_token_optimizer.log
from ua_token_optimizer.romanization import config

logger = logging.getLogger(__name__)


def main_versions(summary: pd.DataFrame) -> pd.DataFrame:
    """Return each language's main transliteration, one row per split, language and tokenizer."""
    main = {lang: spec.versions[0] for lang, spec in config.LANGUAGES.items()}
    return summary[summary.latin_vs_cyrillic_pct.notna() & (summary.version == summary.lang.map(main))]


def agreement(rows: pd.DataFrame) -> dict[str, float]:
    """Return how often devtest and dev agree on which script is cheaper, and how many devtest intervals include 0."""
    a = rows[rows.split == "devtest"].set_index(["lang", "tokenizer"]).latin_vs_cyrillic_pct
    b = rows[rows.split == "dev"].set_index(["lang", "tokenizer"]).latin_vs_cyrillic_pct.reindex(a.index)
    devtest = rows[rows.split == "devtest"]
    return {
        "cells": len(a),
        "same_sign": int(((a > 0) == (b > 0)).sum()),
        "max_abs_difference_points": round(float((a - b).abs().max()), 2),
        "devtest_intervals_including_zero": int(((devtest.ci_lo <= 0) & (devtest.ci_hi >= 0)).sum()),
    }


def languages(devtest: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return, per language, on how many tokenizers Latin costs significantly more or less, and the median change."""
    out = {}
    for lang, g in devtest.groupby("lang", sort=False):
        out[lang] = {
            "latin_costlier": int((g.ci_lo > 0).sum()),
            "latin_cheaper": int((g.ci_hi < 0).sum()),
            "tokenizers": len(g),
            "median_pct": round(float(g.latin_vs_cyrillic_pct.median()), 2),
        }
    return out


def coverage_correlations(devtest: pd.DataFrame, cover: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return Spearman's rho of the Latin change with single-token coverage, within each Slavic language and pooled."""
    points = devtest.merge(cover, on=["lang", "tokenizer"])
    out = {}
    for lang, g in [*points.groupby("lang", sort=False), ("pooled", points)]:
        rho, p = stats.spearmanr(g.single_token_pct, g.latin_vs_cyrillic_pct)
        out[lang] = {"rho": round(float(rho), 3), "p": float(f"{p:.3g}"), "n": len(g)}
    return out


def parity(devtest: pd.DataFrame, summary: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    """Return the range over tokenizers of Serbian against Croatian, and of Ukrainian and Russian against English."""
    rows = summary[summary.split == "devtest"]
    croatian = rows[rows.lang == "hrv_Latn"].set_index("tokenizer").parity_latin
    serbian = devtest[devtest.lang == "sr"].set_index("tokenizer")
    out = {
        "sr_over_hr": {
            s: [round(float(x.min()), 3), round(float(x.max()), 3)]
            for s, x in (("latin", serbian.parity_latin / croatian), ("cyrillic", serbian.parity_cyrillic / croatian))
        }
    }
    for lang in ("uk", "ru"):
        x = devtest[devtest.lang == lang]
        out[f"{lang}_over_en"] = {
            s: [round(float(x[f"parity_{s}"].min()), 2), round(float(x[f"parity_{s}"].max()), 2)]
            for s in ("cyrillic", "latin")
        }
    return out


def web_shares(sizes: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Return each language's Cyrillic and Latin FineWeb-2 gigabytes and the Latin share."""
    out = {}
    for lang, spec in config.LANGUAGES.items():
        cyrillic, latin = (sizes[f"{spec.web}_{s}"]["train_parquet_bytes"] / 1e9 for s in ("Cyrl", "Latn"))
        out[lang] = {
            "cyrillic_gb": round(cyrillic, 3),
            "latin_gb": round(latin, 3),
            "latin_share_pct": round(100 * latin / (cyrillic + latin), 1),
        }
    return out


def main() -> None:
    """Write the analysis of the romanization results."""
    ua_token_optimizer.log.setup()
    results = ua_token_optimizer.config.RESULTS
    summary = pd.read_csv(results / "romanization_languages.csv")
    rows = main_versions(summary)
    devtest = rows[rows.split == "devtest"]
    out = {
        "agreement": agreement(rows),
        "languages": languages(devtest),
        "coverage_spearman": coverage_correlations(devtest, pd.read_csv(results / "romanization_coverage.csv")),
        "parity": parity(devtest, summary),
        "web": web_shares(json.loads((results / "romanization_web.json").read_text(encoding="utf-8"))),
    }
    logger.info("agreement %s; pooled coverage rho %s", out["agreement"], out["coverage_spearman"]["pooled"])
    text = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
    (results / "romanization_analysis.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
