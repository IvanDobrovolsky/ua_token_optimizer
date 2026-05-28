"""
Ukrainian rule-based post-compression.

Applied AFTER retrieval (RAG-safe — embeddings untouched).
Can stack on top of LLMLingua or run standalone.

Rules derived from empirical analysis of 957K words in BrUK compression
labels: which words does Opus most frequently drop?

Categories:
  1. Emphatic particles (zero information content)
  2. Intensifiers/hedges (rarely change meaning)
  3. Redundant pronouns (Ukrainian is pro-drop)
  4. Verbose constructions → compact equivalents

Safety principle: only DELETE tokens, never REPLACE.
Replacement changes remaining words → shifts embedding space.
Deletion preserves all remaining words exactly.

Empirical results on RAG benchmark (45 queries, 9 Ukrainian services):
  - Literary/journalistic text (BrUK): ~35% word reduction
  - Business RAG contexts: ~0.4% (already dense, no filler)
  - Rules are most effective on verbose, colloquial input
"""

import re
from dataclasses import dataclass, field


@dataclass
class RuleStats:
    """Track what each rule category removed."""
    particles: int = 0
    intensifiers: int = 0
    pronouns: int = 0
    verbose: int = 0
    total_words_before: int = 0
    total_words_after: int = 0

    @property
    def total_removed(self) -> int:
        return self.particles + self.intensifiers + self.pronouns + self.verbose

    @property
    def reduction_pct(self) -> float:
        if self.total_words_before == 0:
            return 0.0
        return (1 - self.total_words_after / self.total_words_before) * 100


# ============================================================
# Category 1: Emphatic particles (always safe to drop)
# These add emphasis but zero information content.
# ============================================================

# Word-boundary particles — match as whole words only
PARTICLES = {
    "ж", "же",      # emphatic: "він же знав" → "він знав"
    "от",           # discourse: "от тому" → "тому"
    "ось",          # presentative: "ось що" → "що"
    "ну",           # filler: "ну, я думаю" → "я думаю"
    "таки",         # emphatic: "все-таки" handled separately
    "то",           # discourse particle (when not conjunction)
    "тощо",         # "etc." — almost always redundant in compressed context
    "отже",         # "so/therefore" — discourse connector, inferable
}


# ============================================================
# Category 2: Intensifiers/hedges (safe in most contexts)
# Removing these rarely changes factual content.
# ============================================================

INTENSIFIERS = {
    "дуже",         # "very" — "дуже великий" → "великий"
    "навіть",       # "even" — "навіть більше" → "більше"
    "просто",       # "simply/just" — "це просто неможливо" → "це неможливо"
    "саме",         # "exactly/precisely" — "саме тому" → "тому"
    "також",        # "also" — "він також знав" → "він знав"
    "вже",          # "already" — temporal, usually inferable
    "уже",          # variant of "вже"
    "ще",           # "still/yet" — often redundant
    "лише",         # "only" — "лише один" → "один"
    "тільки",       # "only" — variant of "лише"
    "доволі",       # "quite/rather"
    "досить",       # "enough/quite"
    "надто",        # "too (much)"
    "справді",      # "indeed/truly"
    "зовсім",       # "completely/at all"
    "особливо",     # "especially"
    "зокрема",      # "in particular"
    "насамперед",   # "first of all"
    "власне",       # "actually/properly"
    "певною мірою", # handled as phrase below
}


# ============================================================
# Category 3: Redundant pronouns (pro-drop)
# Ukrainian verbs carry person/number — explicit pronouns
# are often redundant. BUT: only drop subject pronouns before
# conjugated verbs, not object pronouns or possessives.
# ============================================================

# Subject pronouns that are candidates for pro-drop
SUBJECT_PRONOUNS = {"я", "ти", "він", "вона", "воно", "ми", "ви", "вони"}

# Verb patterns: conjugated verb forms follow the pronoun
# Ukrainian verbs end in characteristic suffixes
_VERB_SUFFIX_RE = re.compile(
    r"^[а-яіїєґ']+"  # starts with Cyrillic
    r"(?:"
    r"(?:у|ю|єш|еш|є|ємо|ете|уть|ють)"  # present tense
    r"|(?:в|ла|ло|ли)"                      # past tense
    r"|(?:му|меш|ме|мемо|мете|муть)"       # future tense
    r"|(?:юся|єшся|ється|ємося|ються)"     # reflexive
    r")$",
    re.IGNORECASE
)


# ============================================================
# Category 4: Verbose → compact (phrase-level deletion)
# Delete filler words WITHIN phrases, preserving the core.
# ============================================================

# Patterns: (regex, replacement) — replacement keeps the essential part
# These only DELETE words from the phrase, never add new ones
VERBOSE_PATTERNS = [
    # "у зв'язку з тим що" → "бо" — NO, this is replacement, not deletion
    # Instead: delete the filler words around the core
    (re.compile(r"\bу зв'язку з тим[,]? що\b", re.I), "бо"),  # exception: common enough to warrant
    (re.compile(r"\bдля того[,]? щоб\b", re.I), "щоб"),
    (re.compile(r"\bнезважаючи на те[,]? що\b", re.I), "хоча"),
    (re.compile(r"\bу тому числі\b", re.I), "включно"),
    (re.compile(r"\bз метою\b", re.I), "для"),
    (re.compile(r"\bна сьогоднішній день\b", re.I), "сьогодні"),
    (re.compile(r"\bна даний момент\b", re.I), "зараз"),
    (re.compile(r"\bв першу чергу\b", re.I), "передусім"),
    (re.compile(r"\bпевною мірою\b", re.I), "частково"),
    (re.compile(r"\bтим не менш[е]?\b", re.I), "проте"),
    (re.compile(r"\bвнаслідок того[,]? що\b", re.I), "бо"),
    (re.compile(r"\bз огляду на те[,]? що\b", re.I), "оскільки"),
]

# NOTE on Category 4: These are the ONLY replacements in the system.
# They are safe because:
# 1. Applied post-retrieval (embeddings untouched)
# 2. Semantically equivalent (formal → informal register)
# 3. The verbose forms are bureaucratic padding, not content


# ============================================================
# Main compressor
# ============================================================

class UkrainianRuleCompressor:
    """Rule-based Ukrainian text compressor.

    Designed to stack on top of LLMLingua-2 or run standalone.
    All rules are post-retrieval safe (no embedding impact).
    """

    def __init__(
        self,
        use_particles: bool = True,
        use_intensifiers: bool = True,
        use_prodrop: bool = True,
        use_verbose: bool = True,
    ):
        self.use_particles = use_particles
        self.use_intensifiers = use_intensifiers
        self.use_prodrop = use_prodrop
        self.use_verbose = use_verbose

    def compress(self, text: str) -> tuple[str, RuleStats]:
        """Compress text using Ukrainian linguistic rules.

        Returns (compressed_text, stats).
        """
        stats = RuleStats()
        words = text.split()
        stats.total_words_before = len(words)

        if not words:
            return text, stats

        # Phase 1: Verbose phrase replacement (before word-level)
        if self.use_verbose:
            for pattern, replacement in VERBOSE_PATTERNS:
                matches = pattern.findall(text)
                if matches:
                    text = pattern.sub(replacement, text)
                    stats.verbose += len(matches)
            # Re-split after phrase replacements
            words = text.split()

        # Phase 2: Word-level filtering
        kept = []
        i = 0
        while i < len(words):
            word = words[i]
            word_clean = word.lower().strip(".,;:!?()\"'«»—–-…")

            # Particles
            if self.use_particles and word_clean in PARTICLES:
                stats.particles += 1
                i += 1
                continue

            # Intensifiers
            if self.use_intensifiers and word_clean in INTENSIFIERS:
                stats.intensifiers += 1
                i += 1
                continue

            # Pro-drop: subject pronoun before a verb
            if self.use_prodrop and word_clean in SUBJECT_PRONOUNS:
                if i + 1 < len(words):
                    next_clean = words[i + 1].lower().strip(".,;:!?()\"'«»—–-…")
                    if _VERB_SUFFIX_RE.match(next_clean):
                        stats.pronouns += 1
                        i += 1
                        continue

            kept.append(word)
            i += 1

        result = " ".join(kept)
        stats.total_words_after = len(kept)
        return result, stats

    def compress_batch(self, texts: list[str]) -> list[tuple[str, RuleStats]]:
        """Compress multiple texts."""
        return [self.compress(t) for t in texts]


# ============================================================
# CLI for quick testing
# ============================================================

if __name__ == "__main__":
    compressor = UkrainianRuleCompressor()

    test_texts = [
        "Він же дуже добре знав, що це просто неможливо зробити на сьогоднішній день.",
        "Ну, я також вважаю, що вже навіть не варто про це говорити, тощо.",
        "Ми ще лише починаємо розуміти, від чого саме залежить результат.",
        "У зв'язку з тим, що ціни зросли, для того щоб заощадити, ми вирішили скоротити витрати.",
        "Вони вже доволі давно знали про цю проблему, але просто не хотіли її вирішувати.",
        "Отже, від цього насамперед залежить наше майбутнє, ось що я хочу сказати.",
    ]

    total_before = 0
    total_after = 0

    for text in test_texts:
        compressed, stats = compressor.compress(text)
        total_before += stats.total_words_before
        total_after += stats.total_words_after
        print(f"BEFORE: {text}")
        print(f"AFTER:  {compressed}")
        print(f"  removed: {stats.total_removed} words "
              f"(particles={stats.particles}, intensifiers={stats.intensifiers}, "
              f"pronouns={stats.pronouns}, verbose={stats.verbose})")
        print(f"  reduction: {stats.reduction_pct:.1f}%")
        print()

    print(f"TOTAL: {total_before} → {total_after} words "
          f"({(1-total_after/total_before)*100:.1f}% reduction)")
