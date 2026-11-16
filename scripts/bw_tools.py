"""Noise-guided batch-size warm-up (McCandlish et al. 2018, "An Empirical Model of Large-Batch
Training"): the gradient noise scale B_noise grows during training, and a batch above B_noise
spends examples on little extra progress. The king picks one batch R for the whole run.

During warm-up each optimizer step of R rows is split into two updates of ~R/2 rows (an extra
optimizer step in the middle) while the estimated noise scale is below R. The extra update uses
the paper's step-size rule eps(B) ~ 1/(1 + B_noise/B) relative to the planned batch:
    lr_inner = lr * (1 + B_noise/R) / (1 + B_noise/(R/2))
The noise scale is interpolated from the king's own two measurements (LR-search warmup and the
100-step s1 probe). Scheduler, step counts, evaluation cadence and soup are untouched: only extra
updates are added inside a step. Members never warm up (only the a0 trainer is armed).
"""
from typing import Optional

import torch

import math

ENABLED = False             # B3 dropped from the candidate (no consistent gain, OOM risk); plan() never arms it
CAP_EPOCH_FRAC = 0.5
WARM_CAP_EPOCH_FRAC = 0.10   # B3 warm-up never longer than 10% of an epoch: its half-size updates (and the
                             # tighter checkpointing they need) are for the noisy first steps only
RAMP_FRAC = 0.5          # B1: linear ramp over the first half of the planned a0 steps
SCHEDULES = ("noise", "linear", "lr")
SCHEDULE = "noise"       # this build's batch schedule: B3 "noise", B1 "linear", B2 "lr"
MIN_STEPS = 10
MIN_HALF_ROWS = 2

PLAN = {"active": False, "reason": "not_planned", "until_step": 0, "rows": 0, "half": 0,
        "points": [], "inner_updates": 0, "schedule": "noise", "split_steps": 0, "steps_seen": 0}


def target_rows(schedule: str, rows: float, step: int, max_steps: int, lr: float, lr_peak: float) -> float:
    """B1 'linear': R/2 -> R over the first RAMP_FRAC of the run. B2 'lr': R/2 at peak LR, R at LR 0."""
    half = rows / 2.0
    if schedule == "linear":
        span = max(1.0, RAMP_FRAC * float(max_steps or 0))
        return half + half * min(1.0, float(step) / span)
    if schedule == "lr":
        frac = 0.0 if not lr_peak or lr_peak <= 0 else max(0.0, min(1.0, float(lr) / float(lr_peak)))
        return half + half * (1.0 - frac)
    return rows


def split_fraction(rows: float, target: float) -> float:
    """Fraction of steps split into 2 updates so the average rows per update equals `target`:
    average = rows / (1 + f)  =>  f = rows/target - 1, clamped to [0, 1]."""
    if target <= 0:
        return 0.0
    return max(0.0, min(1.0, rows / float(target) - 1.0))


def dither(step: int, f: float, acc: float) -> tuple:
    """Deterministic error-diffusion: split this step if the running total of f crosses 1."""
    acc = acc + f
    if acc >= 1.0 - 1e-9:
        return True, acc - 1.0
    return False, acc


def noise_at(step: float, points: list) -> Optional[float]:
    """Linear interpolation of B_noise (rows) over steps; flat outside the measured range."""
    pts = sorted((float(s), float(b)) for s, b in points if s is not None and b and b > 0)
    if not pts:
        return None
    if step <= pts[0][0]:
        return pts[0][1]
    for (s0, b0), (s1, b1) in zip(pts, pts[1:]):
        if step <= s1:
            return b0 + (b1 - b0) * (step - s0) / max(1e-9, s1 - s0)
    return pts[-1][1]


def step_reaching(rows: float, points: list) -> Optional[float]:
    """First step where the interpolated noise scale reaches `rows`, or None if never measured."""
    pts = sorted((float(s), float(b)) for s, b in points if s is not None and b and b > 0)
    if not pts:
        return None
    if pts[0][1] >= rows:
        return pts[0][0]
    for (s0, b0), (s1, b1) in zip(pts, pts[1:]):
        if b1 >= rows > b0:
            return s0 + (rows - b0) * (s1 - s0) / max(1e-9, b1 - b0)
    return None


def lr_factor(b_noise: float, rows: float, half: float) -> float:
    """Paper's eps_opt(B) ratio for a half-size update vs the planned batch (always <= 1)."""
    if not b_noise or b_noise <= 0 or half <= 0 or rows <= 0:
        return 1.0
    return float((1.0 + b_noise / rows) / (1.0 + b_noise / half))


def plan(*, rows: int, micro: int, accum: int, steps_per_epoch: int, gns_warmup: Optional[dict],
         gns_s1: Optional[dict], schedule: str = "noise") -> dict:
    """Decide whether and for how long to warm up. Never raises."""
    PLAN.update(active=False, until_step=0, rows=int(rows), half=0, points=[], inner_updates=0,
                schedule=schedule, split_steps=0, steps_seen=0, acc=0.0)
    try:
        pts = []
        if not ENABLED:
            PLAN["reason"] = "disabled"
            return dict(PLAN)
        if schedule not in SCHEDULES:
            PLAN["reason"] = f"unknown_schedule:{schedule}"
            return dict(PLAN)
        for g in (gns_warmup, gns_s1):
            if g and g.get("b_noise_rows") and g.get("n_steps"):
                pts.append((float(g["n_steps"]), float(g["b_noise_rows"])))
        PLAN["points"] = pts
        if not pts and schedule == "noise":
            PLAN["reason"] = "no_noise_measurement"
            return dict(PLAN)
        if accum >= 2:
            half = rows // 2 if accum % 2 == 0 else 0
        else:
            half = micro // 2
        if half < MIN_HALF_ROWS:
            PLAN["reason"] = f"batch_too_small_to_split(rows={rows},micro={micro},accum={accum})"
            return dict(PLAN)
        if schedule in ("linear", "lr"):
            PLAN.update(active=True, until_step=10 ** 9, half=int(half), reason=f"schedule_{schedule}")
            return dict(PLAN)
        if noise_at(0, pts) >= rows:
            PLAN["reason"] = "noise_already_above_batch"
            return dict(PLAN)
        cap = int(min(CAP_EPOCH_FRAC, WARM_CAP_EPOCH_FRAC) * max(1, int(steps_per_epoch)))
        reach = step_reaching(rows, pts)
        until = int(min(cap, reach) if reach is not None else cap)
        if until < MIN_STEPS:
            PLAN["reason"] = f"warmup_too_short({until})"
            return dict(PLAN)
        PLAN.update(active=True, until_step=until, half=int(half),
                    reason=("noise_reaches_batch" if reach is not None and reach <= cap else "epoch_cap"))
    except Exception as exc:
        PLAN.update(active=False, reason=f"plan_error:{type(exc).__name__}")
    return dict(PLAN)


def split_rows(inputs: dict) -> Optional[tuple]:
    """Split a collated batch into two halves along the row dimension."""
    ids = inputs.get("input_ids")
    if not torch.is_tensor(ids) or ids.dim() < 2 or ids.shape[0] < 2 * MIN_HALF_ROWS:
        return None
    n = int(ids.shape[0])
    h = n // 2
    a, b = {}, {}
    for k, v in inputs.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n:
            a[k], b[k] = v[:h], v[h:]
        else:
            return None
    return a, b


class BatchWarmupMixin:
    """Only active on a trainer with `_bw_on = True` and while PLAN says so."""

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        out = super().get_batch_samples(epoch_iterator, num_batches, device)
        self._bw_calls = 0
        try:
            self._bw_window = len(out[0])
        except Exception:
            self._bw_window = int(self.args.gradient_accumulation_steps)
        return out

    def _bw_warm(self) -> bool:
        if not (PLAN["active"] and getattr(self, "_bw_on", False)):
            return False
        step = int(getattr(self.state, "global_step", 0) or 0)
        if step >= int(PLAN["until_step"]):
            return False
        if PLAN["schedule"] == "noise":
            return True
        # B1/B2: decide once per optimizer step (cached for its micro-batches).
        if getattr(self, "_bw_decided_step", None) != step:
            lr = lr_peak = 0.0
            try:
                lr = float(self.lr_scheduler.get_last_lr()[0])
                lr_peak = float(self.args.learning_rate)
            except Exception:
                pass
            tgt = target_rows(PLAN["schedule"], PLAN["rows"], step,
                              int(getattr(self.state, "max_steps", 0) or 0), lr, lr_peak)
            split, PLAN["acc"] = dither(step, split_fraction(PLAN["rows"], tgt), PLAN.get("acc", 0.0))
            self._bw_decided_step, self._bw_split_now = step, split
            PLAN["steps_seen"] += 1
            PLAN["split_steps"] += int(split)
        return bool(self._bw_split_now)

    def _bw_inner_update(self, model) -> None:
        step = int(getattr(self.state, "global_step", 0) or 0)
        b = noise_at(step, PLAN["points"]) if PLAN["points"] else None
        f = (lr_factor(b, PLAN["rows"], PLAN["half"]) if b
             else (PLAN["half"] / float(max(1, PLAN["rows"]))) ** 0.25)
        gn = float(getattr(self.args, "max_grad_norm", 0.0) or 0.0)
        if gn > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gn)
        opt = self.optimizer
        # accelerate's optimizer wrapper skips step()/zero_grad() outside its gradient-sync points, i.e. in the
        # middle of an accumulation window -- exactly where the accumulation path makes its extra update. Use the
        # real optimizer underneath there; at sync points keep the wrapper (and anything wrapping its step).
        gs = getattr(getattr(self, "accelerator", None), "gradient_state", None)
        synced = bool(getattr(gs, "sync_gradients", True))
        stepper = opt if synced else getattr(opt, "optimizer", opt)
        saved = [g["lr"] for g in stepper.param_groups]
        try:
            for g in stepper.param_groups:
                g["lr"] = g["lr"] * f
            stepper.step()
        finally:
            for g, lr in zip(stepper.param_groups, saved):
                g["lr"] = lr
        stepper.zero_grad(set_to_none=True)
        PLAN["inner_updates"] += 1
        PLAN["real_inner_steps"] = PLAN.get("real_inner_steps", 0) + 1

    def _bw_gc(self, model, warm: bool) -> None:
        """Tighter checkpointing during the warm-up (its split step needs more memory), relaxed after."""
        try:
            import gc_tools
        except Exception:
            return
        m = model
        while hasattr(m, "module"):
            m = m.module
        if warm:
            gc_tools.warmup_enter(m)
        else:
            gc_tools.warmup_exit(m)

    def training_step(self, model, inputs, *args, **kwargs):
        warm = self._bw_warm()
        if warm or getattr(self, "_bw_gc_in", False):
            if warm != getattr(self, "_bw_gc_in", False):
                self._bw_gc(model, warm)
                self._bw_gc_in = warm
        if not warm:
            return super().training_step(model, inputs, *args, **kwargs)
        if int(self.args.gradient_accumulation_steps) >= 2:
            loss = super().training_step(model, inputs, *args, **kwargs)
            self._bw_calls = getattr(self, "_bw_calls", 0) + 1
            window = int(getattr(self, "_bw_window", self.args.gradient_accumulation_steps) or 1)
            if window % 2 == 0 and self._bw_calls == window // 2:
                self._bw_inner_update(model)
            return loss
        halves = split_rows(inputs)
        if halves is None:
            return super().training_step(model, inputs, *args, **kwargs)
        # The king's row-weighted loss normalises every call of a step by the whole window and
        # counts calls down from the number of batches; one batch now takes two calls.
        win = getattr(self, "_rw_window", None)
        if win is not None and getattr(win, "remaining", 0) > 0:
            win.remaining += 1
        l1 = super().training_step(model, halves[0], *args, **kwargs)
        self._bw_inner_update(model)
        l2 = super().training_step(model, halves[1], *args, **kwargs)
        # Each half's loss is normalised over the whole step's window (row-loss / num_items),
        # so the two add up to the full-step loss the trainer would have logged.
        return l1 + l2


_CLASSES: dict = {}


def with_batch_warmup(cls):
    if cls not in _CLASSES:
        _CLASSES[cls] = type(f"BatchWarmup{cls.__name__}", (BatchWarmupMixin, cls), {})
    return _CLASSES[cls]
