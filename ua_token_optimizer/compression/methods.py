"""The compressors compared at one target rate, and whether a compressed context still holds the expected answer."""

import random
import re

import numpy as np
import tiktoken
from llmlingua import PromptCompressor
from pydantic import JsonValue
from sentence_transformers import SentenceTransformer

import ua_token_optimizer.config
from ua_token_optimizer.compression import config

Query = dict[str, JsonValue]
ENC = tiktoken.get_encoding("o200k_base")  # measures the target rate and cuts tokens
STOPWORDS = frozenset(
    """і й та а але або чи що як який яка яке які цей ця це ці той те ті у в на з із зі до від для про за під над при
    без через по о об же ж бо адже тому тож отже також ще вже навіть лише тільки саме дуже досить майже зовсім взагалі є
    був була було були буде будуть має мають можна треба щоб якщо коли де куди він вона воно вони його її їх йому їй ним
    нею них ми ви я ти мене тебе нас вас не ні так ось от усе все всі весь вся""".split()  # noqa: SIM905
)
FIELDS = re.compile(r"(Товар|Ціна|Бренд|Рейтинг|відгук|Продавець|Наявн|грн)", re.IGNORECASE)


def tokens(text: str) -> int:
    """Return the o200k tokens of a text."""
    return len(ENC.encode_ordinary(text))


def truncate(context: str) -> str:
    """Return the first half of the context's tokens."""
    ids = ENC.encode_ordinary(context)
    return ENC.decode(ids[: max(1, int(len(ids) * config.RATE))])


def random_tokens(context: str, seed: int) -> str:
    """Return a random half of the context's tokens, in their order."""
    ids = ENC.encode_ordinary(context)
    keep = sorted(random.Random(seed).sample(range(len(ids)), max(1, int(len(ids) * config.RATE))))
    return ENC.decode([ids[i] for i in keep])


def stopwords(context: str) -> str:
    """Return the context with Ukrainian function words removed from the start until half its tokens are gone."""
    pieces = re.findall(r"\S+|\s+", context)
    candidates = [
        i
        for i, t in enumerate(pieces)
        if t.strip() and not re.search(r"\d", t) and re.sub(r"\W", "", t).lower() in STOPWORDS
    ]
    target = tokens(context) * (1 - config.RATE)
    out, dropped = list(pieces), 0
    for i in candidates:
        if dropped >= target:
            break
        dropped += tokens(pieces[i])
        out[i] = ""
    return re.sub(r"[ \t]{2,}", " ", "".join(out))


def field_lines(context: str) -> str:
    """Return only the lines that carry a structured field or a number of three or more digits."""
    return "\n".join(line for line in context.split("\n") if FIELDS.search(line) or re.search(r"\d{3,}", line))


def extractive(context: str, question: str, embedder: SentenceTransformer) -> str:
    """Return the product blocks most similar to the question, kept in their order until half the tokens are used."""
    blocks = [b for b in context.split("\n\n") if b.strip()]
    if len(blocks) <= 1:
        return truncate(context)
    e = embedder.encode(blocks, show_progress_bar=False)
    q = embedder.encode([question], show_progress_bar=False)[0]
    similarity = e @ q / (np.linalg.norm(e, axis=1) * np.linalg.norm(q) + 1e-9)
    budget, used, keep = int(tokens(context) * config.RATE), 0, []
    for i in np.argsort(-similarity):
        n = tokens(blocks[i])
        if used + n > budget and keep:
            break
        keep.append(i)
        used += n
    return "\n\n".join(blocks[i] for i in sorted(keep))


def retained(q: Query, text: str) -> bool:
    """Return whether the text still holds the query's expected values as strings."""
    expected, kind = q["expected"], q["type"]
    if kind in ("price", "cheapest", "expensive"):
        return str(expected["price"]) in text
    if kind == "top3":
        return all(str(p["price"]) in text for p in expected)
    if kind == "budget":
        return any(str(p["price"]) in text for p in expected)
    if kind == "compare":
        return str(expected["p1_rating"]) in text and str(expected["p2_rating"]) in text
    return expected["brand"].lower() in text.lower()


class Compressors:
    """Every compressor, sharing the retrieval embedder and one LLMLingua-2 model."""

    def __init__(self, embedder: SentenceTransformer) -> None:
        self.embedder = embedder
        name, revision = config.LLMLINGUA
        self.model = PromptCompressor(
            name, device_map="cpu", use_llmlingua2=True, model_config={"revision": revision, "trust_remote_code": False}
        )

    def llmlingua2(self, context: str) -> str:
        """Return the context compressed by LLMLingua-2 to the target rate."""
        return self.model.compress_prompt(context=[context], rate=config.RATE)["compressed_prompt"]

    def all(self, context: str, q: Query, index: int) -> dict[str, str]:
        """Return the context as every method compresses it; random draws with the seed plus the query's index."""
        return {
            "none": context,
            "truncate": truncate(context),
            "random": random_tokens(context, ua_token_optimizer.config.SEED + index),
            "stopword": stopwords(context),
            "fieldprune": field_lines(context),
            "extractive": extractive(context, q["uk"], self.embedder),
            "llmlingua2": self.llmlingua2(context),
        }
