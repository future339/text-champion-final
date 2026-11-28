"""Candidate G2B: a floor on the tokens per optimizer step for big-data Instruct tasks.

On a big dataset the time budget covers well under an epoch and the throughput pick tends to a small step. In the
19-model sweep the same pipeline on instruct-aira (LFM2.5-2.6B, 121.7k examples) scored 0.4294 with 8 x accum 16 =
128 packed rows (~60.7k tokens per step) against 0.4806 for the king's 8 x accum 4 = 32 rows (~15.2k tokens), a
-10.65% gap on 94% of the test rows; the same C code on Qwen2-0.5B / aira scored 2.2% better at 128 than at 64 rows.

"Big data" is counted in ORIGINAL examples (the validator's row count, >= big_data.min_rows(), 40k by default), not in
packed rows (packing turns 66.5k finance-alpaca-ko examples into ~10k rows). The floor is in tokens, since a packed
row holds a very different number of tokens on different tasks.

Only the gradient accumulation is raised, never the micro batch, so the activation memory measured by the memory
probe is unchanged (no new OOM risk): accum = ceil(MIN_TOKENS / (micro * world_size * tokens_per_row)), capped by
batch_policy.max_accum(). The caller recomputes rows / tokens / steps; the usual LR rescale for the new batch follows.
The floor never cuts an epoch below MIN_STEPS optimizer steps (aira kept 548 at 128 rows): accum is also capped at
n_rows / (micro * world_size * MIN_STEPS).
Switches: SN56_BIG_BATCH (default on), SN56_BIG_BATCH_MIN_TOKENS (default 60000), SN56_BIG_BATCH_MIN_STEPS (250).
"""
import math
import os

import big_data


def enabled() -> bool:
    return os.environ.get("SN56_BIG_BATCH", "1").strip().lower() not in ("0", "false", "no", "off")


def min_tokens() -> int:
    try:
        return max(1, int(float(os.environ.get("SN56_BIG_BATCH_MIN_TOKENS", "60000"))))
    except ValueError:
        return 60000


def min_steps() -> int:
    try:
        return max(1, int(float(os.environ.get("SN56_BIG_BATCH_MIN_STEPS", "250"))))
    except ValueError:
        return 250


def floor_accum(n_examples: int, micro: int, accum: int, world_size: int, row_tokens: float,
                max_accum: int, n_rows: int = 0) -> tuple:
    """(new_accum, reason). Unchanged unless the task is big-data and a step holds fewer than min_tokens() tokens."""
    if not enabled():
        return accum, "disabled"
    if int(n_examples) < big_data.min_rows():
        return accum, "not_big_data"
    ws = max(1, int(world_size))
    micro = max(1, int(micro))
    row_tokens = float(row_tokens or 0.0)
    if row_tokens <= 0:
        return accum, "no_row_tokens"
    per_accum = micro * ws * row_tokens
    if per_accum * max(1, int(accum)) >= min_tokens():
        return accum, "already_above_floor"
    need = int(math.ceil(min_tokens() / per_accum))
    cap = max(1, int(max_accum))
    if n_rows and n_rows > 0:
        cap = min(cap, max(1, int(n_rows) // (micro * ws * min_steps())))
    new = max(int(accum), min(need, cap))
    if new <= accum:
        return accum, "capped_by_steps" if need > accum else "already_above_floor"
    return new, ("raised" if new >= need else "raised_capped")
