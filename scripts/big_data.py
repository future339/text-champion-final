"""Big-dataset mode: when the planned epochs of the main run take a large share of the time budget, spend the budget
on ONE long main run at the fastest batch size instead of splitting it between a shortened main run and soup members.

Why: on a 74k-row task (Qwen2-0.5B, tournament 2026-11-16) this strategy trained two ~1.8-epoch passes at batch 32
and scored 0.792; the round winner trained one 3-epoch pass at batch 64 (1.67x the rows) and scored 0.741.

Two triggers, both off for small datasets (fewer than PACKED_MIN_ROWS training rows, counted after packing), which
keep the normal behaviour, and the batch trigger is also off on unpacked data (see set_packed):
  batch_trigger()  before the LR search, from the batch probe: pick the fastest batch (throughput fraction 1.0)
  decide()         after the LR search, from the measured step time: hold the main run to its planned horizon
                   (the priced stop rule and the "a member still fits" extension gate stand down)
The overfit patience rule and the time-overrun shrink are untouched: they still stop or shorten a run that needs it.

  SN56_BIG_DATA=0                 switch the whole mode off
  SN56_BIG_DATA_PACKED_MIN_ROWS   training rows (after packing) below which the two triggers never arm (default 15000)
  SN56_BIG_DATA_MIN_ROWS          ORIGINAL examples below which a task is not "big data" for big_batch.py and
                                  branch_members.c_mode (min_rows(), default 40000; not used by the triggers here)

Packed floor 15000 (was the 40000 example floor): replay of the real task 5b874521 (augmented Qwen2.5-Math-1.5B,
50.7k examples -> 17.2k packed rows, 1 h, tournament 2026-12-07) under the validator contract and its evaluator:
floor 40000 -> the main run stopped after 1 epoch and four soup members took the other ~27 min for -0.003 dev:
test loss 1.2745 / 1.2733 (two runs; 9th of 10 real miners); floor 10000 -> fastest batch, main run ~2.4 epochs:
1.2685 (7th; winner 1.2653). The 8.9k-row task a15b846a (2nd of 8 real miners) stays below the floor, unchanged.
  SN56_BIG_DATA_BATCH_CLOCK       share of the budget the planned epochs need at the default batch (default 0.20)
  SN56_BIG_DATA_RUN_SHARE         share of the remaining time one full main run needs (default 0.30)
"""
import os

ENV = "SN56_BIG_DATA"
MIN_ROWS = 40000          # original examples: big_batch.py / branch_members.c_mode
PACKED_MIN_ROWS = 15000   # packed training rows: the two triggers below
BATCH_CLOCK = 0.20
RUN_SHARE = 0.30
_FALSY = ("0", "false", "no", "off")

_ACTIVE = False
_BATCH = False
_PACKED = True
INFO: dict = {}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in _FALSY


def min_rows() -> int:
    return int(_env_float("SN56_BIG_DATA_MIN_ROWS", MIN_ROWS))


def packed_min_rows() -> int:
    return int(_env_float("SN56_BIG_DATA_PACKED_MIN_ROWS", PACKED_MIN_ROWS))


def set_packed(packed: bool) -> None:
    """Tell the mode whether the training rows are packed. On unpacked (dynamically padded) data the trainer sizes
    batches by a token budget, which is faster than any fixed row count; the fastest-batch pick must not replace it
    (it did on Falcon-H1-0.5B / KOpen-platypus: 28.7k tok/s instead of 45.7k, and the run lost to the king)."""
    global _PACKED
    _PACKED = bool(packed)


def batch_trigger(n_rows: int, clock_share: float) -> bool:
    """True when the batch picker should take the fastest batch: a big dataset whose planned epochs already need a
    large share of the budget at the default (smallest within 90% of peak speed) batch."""
    global _BATCH
    thr = _env_float("SN56_BIG_DATA_BATCH_CLOCK", BATCH_CLOCK)
    _BATCH = bool(enabled() and _PACKED and int(n_rows) >= packed_min_rows() and float(clock_share) >= thr)
    INFO["batch"] = {"n_rows": int(n_rows), "clock_share": round(float(clock_share), 4), "threshold": thr,
                     "packed": _PACKED, "armed": _BATCH}
    return _BATCH


def batch_armed() -> bool:
    return _BATCH


def decide(*, n_train: int, steps_per_epoch: int, t_per_step: float, remaining_secs: float,
           max_epochs: float, log=None) -> bool:
    """Arm the run-length half of the mode. Called once, after the LR search, with the measured step time."""
    global _ACTIVE
    thr = _env_float("SN56_BIG_DATA_RUN_SHARE", RUN_SHARE)
    run_secs = float(steps_per_epoch) * float(max_epochs) * float(t_per_step or 0.0)
    share = run_secs / float(remaining_secs) if remaining_secs and remaining_secs > 0 else 0.0
    _ACTIVE = bool(enabled() and int(n_train) >= packed_min_rows() and share >= thr)
    INFO["run"] = {"n_train": int(n_train), "steps_per_epoch": int(steps_per_epoch),
                   "t_per_step": round(float(t_per_step or 0.0), 5), "max_epochs": float(max_epochs),
                   "run_secs": round(run_secs, 1), "remaining_secs": round(float(remaining_secs or 0.0), 1),
                   "share": round(share, 4), "threshold": thr, "armed": _ACTIVE}
    if log is not None:
        log(f"[sn56][bigdata] {'ARMED' if _ACTIVE else 'off'}: {n_train} rows, {max_epochs:g} epochs = "
            f"{run_secs:.0f}s of {float(remaining_secs or 0.0):.0f}s left (share {share:.2f}, needs >= {thr:.2f}, "
            f"rows >= {packed_min_rows()}); fastest-batch pick {'on' if _BATCH else 'off'}")
    return _ACTIVE


def active() -> bool:
    return _ACTIVE
