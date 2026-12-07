"""v8.5: half the rows per optimizer step (2x optimizer steps per epoch) on single-GPU, non-big-data tasks.

Why: the 11-23 tournament's round winner (5Eh6...) runs the king's code and stops at exactly 2x the king's best step on
both single-GPU Qwen tasks (10000 vs 5000, 807 vs 403) with the same epochs: half the batch the king's throughput floor
(B_thr) picks on the validator's GPUs. The floor is a hardware reading (the smallest batch within `fr` of peak tok/s),
so on a fast GPU it lands on a larger batch than the data wants. Halving is relative to that reading, so it tracks the
validator's hardware the same way the king's pick does.

Halves accumulation first (the micro batch keeps its memory/throughput fit), then the micro batch. The LR prior scales
with the new tokens per step through the existing pow025 rule, and the LR search then runs at the new batch.

Off on multi-GPU (the winner kept the king's batch on the 2-GPU 8B task) and on big data (C's code path).

v8.6 floor: never halve below MIN_ROWS rows per step (default 4). On a slower GPU the king's floor already lands on a
small batch; halving Qwen2/RAG from 4 to 2 rows lost 0.004 there, while halving Qwen-Math from 8 to 4 gained 0.006.
Switches: SN56_HALF_BATCH (release default "1"), SN56_HALF_BATCH_MIN_ROWS (release default "4").
"""
from typing import Optional

import release_defaults

ENV = "SN56_HALF_BATCH"
MIN_ROWS_ENV = "SN56_HALF_BATCH_MIN_ROWS"


def min_rows() -> int:
    try:
        return max(1, int(release_defaults.raw(MIN_ROWS_ENV)))
    except ValueError:
        return 4


def enabled() -> bool:
    return release_defaults.raw(ENV).strip().lower() not in ("0", "false", "no", "off", "")


def halve(micro: int, accum: int) -> Optional[tuple]:
    """(micro, accum) with half the rows per step, or None when already at 1 x 1."""
    micro, accum = max(1, int(micro)), max(1, int(accum))
    if accum >= 2:
        return micro, accum // 2
    if micro >= 2:
        return micro // 2, accum
    return None


def apply(plan, world_size: int, big_data: bool, v3=None) -> str:
    """Halve plan (and the v3 plan that the later noise cap reads) in place. Returns a log reason."""
    if not enabled():
        return "off"
    if int(world_size) > 1:
        return "multi_gpu"
    if big_data:
        return "big_data"
    new = halve(plan.micro, plan.accum)
    if new is None:
        return "at_minimum"
    if new[0] * new[1] * max(1, int(world_size)) < min_rows():
        return f"at_floor ({plan.rows} rows, floor {min_rows()})"
    before = plan.rows
    plan.micro, plan.accum = new
    plan.rows = plan.micro * plan.accum * max(1, int(world_size))
    plan.tokens_est = plan.rows * float(plan.row_tokens)
    plan.steps_per_epoch = max(1, int(plan.n_rows) // max(1, plan.rows))
    if v3 is not None:
        v3.micro, v3.accum, v3.rows, v3.tokens_est = plan.micro, plan.accum, plan.rows, plan.tokens_est
        v3.steps_per_epoch = plan.steps_per_epoch
    return f"halved {before} -> {plan.rows} rows"
