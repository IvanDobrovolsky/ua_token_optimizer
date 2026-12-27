"""The language-model step's settings: the token streams, the model, its training and the evaluation sets."""

import ua_token_optimizer.config

STREAMS = ua_token_optimizer.config.RUNS / "lm_data"  # <condition>/{train,val_uk,val_en}.bin and stats.json
CHECKPOINTS = ua_token_optimizer.config.RUNS / "checkpoints"
LOGS = ua_token_optimizer.config.RUNS / "lm"  # one JSON line per 50 training steps
CONDITIONS = (
    "uk000_v32k",
    "uk010_v32k",
    "uk025_v32k",
    "uk050_v32k",
    "uk075_v32k",
    "uk100_v32k",
)  # the bilingual tokenizers whose streams are prepared
TRAINED = ("uk000_v32k", "uk010_v32k", "uk025_v32k", "uk050_v32k", "uk100_v32k")
TRAIN_CHARS = 400_000_000  # per language, interleaved by characters
VAL_CHARS = 4_000_000  # per language, from the held-out text
MODEL = {"n_layer": 6, "n_head": 6, "d_model": 384, "d_ff": 1024, "seq_len": 512}
TOKEN_BUDGET = 40_000_000  # training tokens per model, the same for every condition
BATCH = 8
ACCUMULATE = 4  # micro-batches per optimizer step
LEARNING_RATE = 8e-4
WARMUP = 0.02  # share of the steps
SEED = 1337
EVAL_CHARS = 1_500_000  # characters of each evaluation text
SIB200 = ("Davlan/sib200", "38977a667f6fc264d5c26ec57a01e16db040b358")
BELEBELE = ("facebook/belebele", "7899cdfa4e1e0d733fd77c848e2c273cb1d32be2")
