"""Candidate M7: importance-weighted (Fisher) merge of the final online soup.

The online soup averages its members with one weight per member for every parameter (1/2, 1/3, ...). Here every
member unit gets one importance per parameter TENSOR (a layer matrix), measured on the dev set:

    F_m[t] = mean over dev micro-batches of  mean_j (d loss / d theta_j)^2     for the elements j of tensor t

normalized by its own mean over tensors (so a member with larger gradients everywhere does not dominate), plus eps.
The merge is, tensor by tensor,

    theta*[t] = sum_m w_m[t] * theta_m[t] / sum_m w_m[t],      w_m[t] = F_m[t] / mean_t(F_m) + eps

so each member counts more where the dev loss is sensitive to its weights. With equal importances it is the plain
average (tested). It is accumulated online (one fp32 copy of the weights, not one per member): every unit is added
when it is accepted, and the merge is read once at the end.

Units: the a0 group (a0 checkpoints + accepted branches, collapsed into one member by v6) is the first unit, each
accepted full member (t_div_lr, t_perturb, ...) is one more. The merged model is shipped only if it beats the final
soup on per-answer dev loss by more than max(REL_FLOOR * dev, paired SE); otherwise nothing changes. 1-GPU only.

Switches: SN56_FISHER (1), SN56_FISHER_EPS (0.1, times the mean importance), SN56_FISHER_MAX_BATCHES (48 dev
micro-batches per unit), SN56_FISHER_REL_FLOOR (0.001).
"""
import math
import os
import time
from typing import Callable, Optional

import torch

_FALSY = ("0", "false", "no", "off")


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return float(default)


def enabled() -> bool:
    # v8.2: off by default: not adopted in 7/7 runs (members are near-copies, so the importance-weighted merge is the
    # plain average); its importance passes only cost member time
    return os.environ.get("SN56_FISHER", "0").strip().lower() not in _FALSY


def eps() -> float:
    v = _float("SN56_FISHER_EPS", 0.1)
    return v if v >= 0 else 0.1


def max_batches() -> int:
    return max(1, int(_float("SN56_FISHER_MAX_BATCHES", 96)))


def micro() -> int:
    """v8.1: dev micro batch of the importance pass (1): at the training micro batch the logits of a large vocabulary
    did not fit next to the member's optimizer state (MiniCPM5-1B: 13.45 GiB requested, 13.05 GiB free)."""
    return max(1, int(_float("SN56_FISHER_MICRO", 1)))


def rel_floor() -> float:
    return max(0.0, _float("SN56_FISHER_REL_FLOOR", 0.001))


def _unwrap(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def tensor_importance(trainer, model, limit: Optional[int] = None) -> tuple:
    """(per-tensor importance {name: float}, n_batches): mean squared gradient per element, over dev micro-batches,
    of the trainer's own training loss. Gradients are cleared afterwards; the weights are not changed."""
    limit = int(limit or max_batches())
    m = _unwrap(model)
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    acc = {n: 0.0 for n, _ in named}
    was_training = m.training
    m.eval()
    n_b = 0
    try:
        dl = trainer.get_eval_dataloader()
        for batch in dl:
            if n_b >= limit:
                break
            batch = trainer._prepare_inputs(batch)
            for _, p in named:
                p.grad = None
            with torch.enable_grad():
                out = trainer.compute_loss(m, batch)
                loss = out[0] if isinstance(out, tuple) else out
                if not torch.isfinite(loss):
                    continue
                loss.backward()
            for n, p in named:
                if p.grad is not None:
                    acc[n] += float(p.grad.detach().float().pow(2).mean())
            n_b += 1
    finally:
        for _, p in named:
            p.grad = None
        if was_training:
            m.train()
    if n_b == 0:
        return {}, 0
    return {n: v / n_b for n, v in acc.items()}, n_b


def clip_hi() -> float:
    v = _float("SN56_FISHER_CLIP", 10.0)
    return v if v >= 1.0 else 10.0


def weights_from(imp: dict, e: Optional[float] = None) -> dict:
    """w[t] = clip(F[t] / median(F) + eps, eps, CLIP); all ones when F is empty or zero.
    v8.1: normalized by the MEDIAN over tensors, not the mean: a few tiny tensors (norm vectors, high gradient per
    element) dominated the mean, so on Nanbeige the median weight was 0.11-0.16 (= the eps floor: a plain average)
    and the max 55-117; the merge then lost to the plain soup on dev (0.54012 vs 0.53963). Clipped to [eps, CLIP]."""
    e = eps() if e is None else float(e)
    vals = sorted(v for v in imp.values() if v == v and math.isfinite(v))
    med = vals[len(vals) // 2] if vals else 0.0
    if med <= 0:
        mean = (sum(vals) / len(vals)) if vals else 0.0
        if mean <= 0:
            return {n: 1.0 for n in imp}
        med = mean
    hi = clip_hi()
    out = {}
    for n, v in imp.items():
        x = (float(v) / med if (v == v and math.isfinite(v)) else 0.0) + e
        out[n] = min(hi, max(e, x))
    return out


class FisherMerge:
    """Online accumulation of sum_m w_m[t] * theta_m[t] and sum_m w_m[t]."""

    def __init__(self) -> None:
        self.S: Optional[dict] = None
        self.W: dict = {}
        self.units: list = []

    def add(self, state: dict, w: dict, label: str = "") -> None:
        if self.S is None:
            self.S = {}
        for n, t in state.items():
            wt = float(w.get(n, 1.0))
            x = t.detach().float().cpu() * wt
            if n in self.S:
                self.S[n].add_(x)
            else:
                self.S[n] = x
            self.W[n] = self.W.get(n, 0.0) + wt
        self.units.append(label)

    def merged(self) -> dict:
        return {n: s / self.W[n] for n, s in (self.S or {}).items() if self.W.get(n, 0.0) > 0}

    def release(self) -> None:
        self.S, self.W = None, {}


def paired_se(before: Optional[list], after: Optional[list]) -> Optional[float]:
    if not before or not after or len(before) != len(after):
        return None
    d = [float(b) - float(a) for b, a in zip(before, after)
         if b is not None and a is not None and math.isfinite(float(b)) and math.isfinite(float(a))]
    if len(d) < 2:
        return None
    mu = sum(d) / len(d)
    var = sum((x - mu) ** 2 for x in d) / (len(d) - 1)
    return math.sqrt(var / len(d))


def decide(dev_soup: float, rows_soup: Optional[list], dev_merge: float, rows_merge: Optional[list]) -> tuple:
    """(adopt, threshold, se): adopt only when the merge lowers dev by more than max(rel_floor * dev, paired SE)."""
    if not (dev_merge == dev_merge and math.isfinite(dev_merge)):
        return False, None, None
    se = paired_se(rows_soup, rows_merge)
    thr = max(rel_floor() * abs(float(dev_soup)), se or 0.0)
    if se is None:
        return False, thr, None
    return (float(dev_soup) - float(dev_merge)) > thr, thr, se
